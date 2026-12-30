//! The `echora` command-line front end.

mod host_paths;
mod layout;
mod prepare;
mod shaders;
mod tune;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use echora_content::{ContentInventory, ContentSource};
use echora_nup::{Node, NupArchive};

#[derive(Debug, Parser)]
#[command(
    name = "echora",
    version,
    about = "Echora: native recompilation runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Describe a NUP file or extracted dump directory.
    Inspect {
        input: PathBuf,
        /// Print the full inventory as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Count every GPU program the game ships (shader containers in its
    /// romfs and executables), read from the NUP without running anything.
    Shaders {
        input: PathBuf,
        /// Print the counts as JSON.
        #[arg(long)]
        json: bool,
        /// Also write each unique program stage there as
        /// stage-<key>.code and .control (the ECHORA_SHADER_DIR layout).
        #[arg(long)]
        dump: Option<PathBuf>,
    },
    /// Decode and hash-check every file in a NUP.
    Verify {
        input: PathBuf,
        /// Worker threads (default: available parallelism).
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Validate the input and place the program's ExeFS in the content cache.
    Import {
        input: PathBuf,
        /// Cache root (default: the platform cache directory, or
        /// ECHORA_CACHE_DIR).
        #[arg(long)]
        cache: Option<PathBuf>,
    },
    /// Import the input, then load and verify every executable module.
    Load {
        input: PathBuf,
        /// Cache root (as for `import`).
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Print the module report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Load the modules and run ahead-of-time code discovery (no code
    /// generation), reporting coverage and unsupported instructions.
    Analyze {
        input: PathBuf,
        /// Cache root (as for `import`).
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Modules whose prologues and relocation targets seed discovery
        /// (default: all). The process entry is always a root.
        #[arg(long, value_delimiter = ',')]
        seed: Vec<String>,
        /// Maximum instructions to discover.
        #[arg(long, default_value_t = 1_000_000)]
        limit: usize,
        /// Write the full report (including every unsupported site) as JSON.
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Create the game process (modules, stack, TLS, entry registers)
    /// without executing guest code, and describe it.
    Boot {
        input: PathBuf,
        /// Cache root (as for `import`).
        #[arg(long)]
        cache: Option<PathBuf>,
    },
    /// Discover code and write the translation (a Cargo workspace of
    /// generated Rust) to the cache, rewriting only changed files.
    Lift {
        input: PathBuf,
        /// Cache root (as for `import`).
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Maximum instructions to discover.
        #[arg(long, default_value_t = 20_000_000)]
        limit: usize,
        /// Guest bytes per generated crate, as a power of two.
        #[arg(long, default_value_t = 16)]
        region_bits: u32,
        /// An internal lift for prepare. Report progress and verify its destination.
        #[arg(long, hide = true)]
        prepare_at: Option<PathBuf>,
    },
    /// Set the game up to run: lift the game and build its translation.
    /// Does nothing when this build of Echora already prepared it.
    Prepare {
        input: PathBuf,
        /// Cache root (as for `import`).
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Build jobs (default: what the processors and memory allow).
        #[arg(long, short)]
        jobs: Option<usize>,
        /// Only report whether the game is prepared (exit status 0 if so).
        #[arg(long)]
        check: bool,
        /// Prepare again even when already prepared.
        #[arg(long)]
        force: bool,
        /// Stop when standard input closes (for a front end that keeps it
        /// open while it runs).
        #[arg(long)]
        stop_with_stdin: bool,
    },
    /// Collect a local profile, apply it to a prepared runner, or restore the ordinary build.
    Tune {
        #[arg(value_enum)]
        mode: tune::Mode,
        input: PathBuf,
        /// Cache root (as for `import`).
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Build jobs (default follows `prepare`).
        #[arg(long, short)]
        jobs: Option<usize>,
    },
    /// Run the built translation of the input's program (see `lift`).
    Run {
        input: PathBuf,
        /// Cache root (as for `import`).
        #[arg(long)]
        cache: Option<PathBuf>,
        /// Guest instruction budget.
        #[arg(long, default_value_t = 1_000_000_000)]
        budget: u64,
    },
    /// List the most active guest regions in a host profile. The output
    /// can be saved as a file for ECHORA_LIFT_OPTIONS_REGIONS.
    HotRegions {
        /// Directory of the translation that produced the profile.
        translation: PathBuf,
        /// ECHORA_HOST_PROFILE from a run of this build on Linux.
        profile: PathBuf,
        /// Restrict ranking to these guest thread IDs (comma separated).
        #[arg(long, value_delimiter = ',', value_parser = clap::value_parser!(u64).range(1..))]
        guest_threads: Vec<u64>,
        /// Fraction of samples in generated guest code to include.
        #[arg(long, default_value_t = 0.95)]
        coverage: f64,
    },
    /// Write a translation's code layout from a run's host profile
    /// (ECHORA_HOST_PROFILE): per library, the functions its guest threads
    /// ran, hottest first, to <translation>/layout/<file>.order. The next
    /// build links those functions first with 2 MiB aligned segments (only
    /// the final links run again), and the runtime then puts their code on
    /// 2 MiB pages.
    Layout {
        /// The translation directory (`translation:` in prepare's output).
        translation: PathBuf,
        /// The host profile of a run of that translation's build. Profile a
        /// long stretch (the forest scene: some 2000 presents): its 1 kHz
        /// samples over a few hundred presents miss warm functions, which
        /// then fall outside the code put on huge pages.
        profile: PathBuf,
        /// Share of the guest-thread samples the ordered functions hold.
        #[arg(long, default_value_t = 0.999)]
        coverage: f64,
    },
    /// Extract a package subtree from a NUP, verifying every file.
    Extract {
        input: PathBuf,
        dest: PathBuf,
        /// Package index (see `inspect`).
        #[arg(long, default_value_t = 0)]
        package: usize,
        /// Path inside the package, for example `exefs` or `romfs/System`.
        #[arg(long)]
        subtree: Option<String>,
    },
}

fn main() -> ExitCode {
    if let Some(code) = tune::compiler() {
        return code;
    }
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_env("ECHORA_LOG")
                .unwrap_or_else(|_| "info".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

/// Set defaults on the child only, before the Vulkan loader reads its
/// options. Respect a caller's explicit choice, including an empty value.
fn graphics_defaults(command: &mut std::process::Command, inherited: impl Fn(&str) -> bool) {
    for (key, value) in [
        ("ECHORA_GPU", "1"),
        // Ask the translator to expand tensor matrix multiplies.
        ("EDEN_NX2_TENSOR", "1"),
        // Mesa can decode ASTC during upload. The renderer still checks
        // device features and image support before sending packed blocks.
        #[cfg(target_os = "linux")]
        ("vk_require_astc", "true"),
    ] {
        if !inherited(key) {
            command.env(key, value);
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode> {
    match cli.command {
        Command::Inspect { input, json } => {
            let inv = ContentSource::open(&input)?.inventory()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&inv)?);
            } else {
                print_inventory(&inv);
            }
        }
        Command::Shaders { input, json, dump } => {
            shaders::inventory(&input, json, dump.as_deref())?;
        }
        Command::Verify { input, threads } => {
            let archive = NupArchive::open(&input)?;
            let threads = threads
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
            let start = Instant::now();
            let report = archive.verify_contents(threads, &|_| {});
            let secs = start.elapsed().as_secs_f64();
            println!(
                "verified {} files ({} distinct extents, {:.2} GiB) in {secs:.1} s",
                report.files,
                report.extents,
                report.bytes as f64 / f64::from(1 << 30)
            );
            for p in &report.problems {
                println!("  file {}: {}", p.file.0, p.message);
            }
            if !report.ok() {
                return Ok(ExitCode::FAILURE);
            }
        }
        Command::Import { input, cache } => {
            let cache = match cache {
                Some(c) => c,
                None => host_paths::cache_dir()?,
            };
            let source = ContentSource::open(&input)?;
            let inv = source.inventory()?;
            print_inventory(&inv);
            let Some(pkg) = inv.program_package else {
                bail!("the input contains no package with an ExeFS");
            };
            let start = Instant::now();
            let dir = source.materialize_exefs(&inv, pkg, &cache)?;
            tracing::info!(elapsed = ?start.elapsed(), "ExeFS ready");
            println!("exefs: {}", dir.display());
        }
        Command::Load { input, cache, json } => {
            let cache = match cache {
                Some(c) => c,
                None => host_paths::cache_dir()?,
            };
            let source = ContentSource::open(&input)?;
            let inv = source.inventory()?;
            let Some(pkg) = inv.program_package else {
                bail!("the input contains no package with an ExeFS");
            };
            let dir = source.materialize_exefs(&inv, pkg, &cache)?;
            let start = Instant::now();
            let modules = echora_loader::load_exefs(&dir)?;
            let elapsed = start.elapsed();
            if json {
                println!("{}", serde_json::to_string_pretty(&modules)?);
            } else {
                for m in &modules {
                    println!(
                        "{:<8} build {} flags {:#04x} image {:#x} bss {:#x}",
                        m.name,
                        hex_prefix(&m.build_id),
                        m.flags,
                        m.image_size,
                        m.bss_size
                    );
                    for (label, s) in ["text", "rodata", "data"].iter().zip(m.segments()) {
                        println!(
                            "  {label:<6} {:>10} bytes at {:#09x}  {:?}  sha256 {}",
                            s.bytes.len(),
                            s.memory_offset,
                            s.compression,
                            if s.hash_verified {
                                "verified"
                            } else {
                                "not stored"
                            }
                        );
                    }
                    print_mod0(m);
                }
            }
            tracing::info!(?elapsed, modules = modules.len(), "ExeFS loaded");
        }
        Command::Analyze {
            input,
            cache,
            seed,
            limit,
            report,
        } => analyze(input, cache, &seed, limit, report.as_deref())?,
        Command::Boot { input, cache } => {
            let cache = match cache {
                Some(c) => c,
                None => host_paths::cache_dir()?,
            };
            let source = ContentSource::open(&input)?;
            let inv = source.inventory()?;
            let Some(pkg) = inv.program_package else {
                bail!("the input contains no package with an ExeFS");
            };
            let dir = source.materialize_exefs(&inv, pkg, &cache)?;
            let program = echora_runtime::bootstrap::load_program(&dir, 0)?;
            let n = &program.npdm;
            println!(
                "program {:016X}, main thread priority {} core {}, stack {:#x}, ACID layout {}",
                n.program_id,
                n.main_thread_priority,
                n.main_thread_core,
                n.main_thread_stack_size,
                n.acid_layout
            );
            println!("service access: {} entries", n.service_access.len());
            for m in &program.modules {
                println!(
                    "  {:<8} at {:#x} ({:#x} bytes)",
                    m.module.name, m.base, m.module.image_size
                );
            }
            let m = &program.machine;
            println!(
                "entry {:#x}, sp {:#x}, tls {:#x}, {} mappings",
                m.core.cpu.pc,
                m.core.cpu.sp,
                m.core.cpu.tpidrro_el0,
                m.memory.mappings().count()
            );
            println!("hooked host entries: {}", m.nvn.hook_addresses().count());
        }
        Command::Lift {
            input,
            cache,
            limit,
            region_bits,
            prepare_at,
        } => {
            lift(input, cache, limit, region_bits, prepare_at.as_deref())?;
        }
        Command::Prepare {
            input,
            cache,
            jobs,
            check,
            force,
            stop_with_stdin,
        } => {
            if stop_with_stdin {
                prepare::stop_with_stdin();
            }
            let cache = match cache {
                Some(c) => c,
                None => host_paths::cache_dir()?,
            };
            let (_, translation) = translation_dir(&input, &cache)?;
            let ready = prepare::is_ready(&translation);
            if check {
                println!("{}", if ready { "prepared" } else { "not prepared" });
                return Ok(if ready {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                });
            }
            if !ready || force {
                prepare::step("lift");
                if !prepare::lift(&input, &cache, &translation)? {
                    // The child reported the cause directly to the launcher.
                    return Ok(ExitCode::FAILURE);
                }
                prepare::step("build");
                prepare::build(&translation, jobs.unwrap_or_else(prepare::default_jobs))?;
                prepare::mark_ready(&translation)?;
            }
            println!("{}ready", prepare::PREFIX);
        }
        Command::Tune {
            mode,
            input,
            cache,
            jobs,
        } => {
            let cache = match cache {
                Some(c) => c,
                None => host_paths::cache_dir()?,
            };
            let (_, translation) = translation_dir(&input, &cache)?;
            tune::build(
                &translation,
                mode,
                jobs.unwrap_or_else(prepare::default_jobs),
            )?;
        }
        Command::HotRegions {
            translation,
            profile,
            coverage,
            guest_threads,
        } => {
            for region in layout::hot_regions(&translation, &profile, coverage, &guest_threads)? {
                println!("{region:x}");
            }
        }
        Command::Layout {
            translation,
            profile,
            coverage,
        } => {
            for (file, functions) in layout::write_order_files(&translation, &profile, coverage)? {
                println!("{file}: {functions} functions");
            }
            println!(
                "order files in {}; the next build of the translation links with them",
                layout::layout_dir(&translation).display()
            );
        }
        Command::Run {
            input,
            cache,
            budget,
        } => {
            let cache = match cache {
                Some(c) => c,
                None => host_paths::cache_dir()?,
            };
            let (exefs, translation) = translation_dir(&input, &cache)?;
            let runner = prepare::runner_path(&translation);
            if !runner.is_file() {
                bail!(
                    "no built translation at {}; run `echora prepare` (or `echora lift` and `cargo build --release -p echora-run` there)",
                    translation.display()
                );
            }
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let report = translation.join(format!("run-{stamp}.json"));
            // A NUP is read in place; a dump directory keeps its data in romfs/.
            let input = input.canonicalize()?;
            let romfs_path = if input.is_dir() {
                input.join("romfs")
            } else {
                input
            };
            if std::env::var_os("ECHORA_RUN_REPORT").is_some_and(|v| v == "on-error") {
                println!("report on error: {}", report.display());
            } else {
                println!("report: {}", report.display());
            }
            let mut command = std::process::Command::new(&runner);
            // ECHORA_CAPTURE_EVERY=N: presented frames are saved as PNGs in
            // run-<stamp>-frames beside the report.
            if (std::env::var_os("ECHORA_CAPTURE_EVERY").is_some()
                || std::env::var_os("ECHORA_CAPTURE_PRESENTS").is_some())
                && std::env::var_os("ECHORA_CAPTURE_DIR").is_none()
            {
                let frames = translation.join(format!("run-{stamp}-frames"));
                println!("frames: {}", frames.display());
                command.env("ECHORA_CAPTURE_DIR", frames);
            }
            command
                .arg(&exefs)
                .arg(budget.to_string())
                .arg(&report)
                .env("ECHORA_ROMFS", romfs_path)
                .env("ECHORA_SETTINGS", host_paths::settings_file()?);
            graphics_defaults(&mut command, |name| std::env::var_os(name).is_some());
            // Compiled shaders are kept beside the translation, for the
            // same program's next run.
            if std::env::var_os("ECHORA_SHADER_CACHE").is_none() {
                command.env("ECHORA_SHADER_CACHE", translation.join("shader-cache"));
            }
            // Saves go under the per-user data directory unless the
            // environment chooses a save or work directory.
            command.env(
                "ECHORA_SAVE_DIR",
                echora_config::save_dir().context("no save directory could be determined")?,
            );
            let status = command
                .status()
                .with_context(|| format!("start {}", runner.display()))?;
            // A refused driver keeps its own code (the launcher names it).
            if status.code() == Some(i32::from(echora_config::UNSUPPORTED_DRIVER_EXIT)) {
                return Ok(ExitCode::from(echora_config::UNSUPPORTED_DRIVER_EXIT));
            }
            if !status.success() {
                return Ok(ExitCode::from(2));
            }
        }
        Command::Extract {
            input,
            dest,
            package,
            subtree,
        } => {
            let archive = NupArchive::open(&input)?;
            let pkg = archive
                .packages()
                .get(package)
                .with_context(|| format!("no package {package}"))?;
            let dir = match subtree.as_deref() {
                None | Some("") => pkg.root,
                Some(path) => match archive.resolve(pkg.root, path) {
                    Some(Node::Dir(d)) => d,
                    Some(Node::File(_)) => bail!("{path} is a file, not a directory"),
                    None => bail!("{path} not found in package {package}"),
                },
            };
            let stats = archive.extract_dir(dir, &dest)?;
            println!(
                "extracted {} files in {} directories ({} bytes) to {}",
                stats.files,
                stats.dirs,
                stats.bytes,
                dest.display()
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

struct Discovered {
    cache: PathBuf,
    exefs_key: String,
    placed: Vec<echora_loader::process::PlacedModule>,
    translation: echora_lift::codegen::Translation,
    elapsed: std::time::Duration,
}

/// Loads the program's modules, places them, seeds discovery and runs it.
fn discover_game(
    input: PathBuf,
    cache: Option<PathBuf>,
    seed: &[String],
    limit: usize,
) -> Result<Discovered> {
    use echora_lift::codegen::{CodeRegion, discover_with_tables};
    use echora_loader::process;

    let cache = match cache {
        Some(c) => c,
        None => host_paths::cache_dir()?,
    };
    let source = ContentSource::open(&input)?;
    let inv = source.inventory()?;
    let Some(pkg) = inv.program_package else {
        bail!("the input contains no package with an ExeFS");
    };
    let dir = source.materialize_exefs(&inv, pkg, &cache)?;
    let exefs_key = inv.packages[pkg]
        .exefs_key
        .clone()
        .context("program package has no ExeFS key")?;
    let placed = process::place_modules(echora_loader::load_exefs(&dir)?);

    let regions: Vec<CodeRegion> = placed
        .iter()
        .map(|p| CodeRegion {
            name: p.module.name.clone(),
            base: p.text_range().start,
            bytes: p.module.text.bytes.clone(),
        })
        .collect();
    let rodata: Vec<CodeRegion> = placed
        .iter()
        .map(|p| CodeRegion {
            name: format!("{}.rodata", p.module.name),
            base: p.rodata_base(),
            bytes: p.module.rodata.bytes.clone(),
        })
        .collect();

    // The process starts in rtld's text; static constructors and exported
    // functions are primary roots, prologues and relocation targets are
    // deferred candidates.
    let mut roots = vec![placed[0].text_range().start];
    let mut deferred = Vec::new();
    for p in &placed {
        if !seed.is_empty() && !seed.contains(&p.module.name) {
            continue;
        }
        let ctors = process::init_array_targets(p);
        let exports = process::exported_function_targets(p);
        let lazy = process::lazy_binding_targets(p);
        let relocs = process::relative_text_targets(p);
        let addresses = process::code_address_targets(p);
        let prologues = process::prologue_targets(p);
        println!(
            "{:<8} seeds: {} constructors, {} exported functions, {} lazy-binding stubs, {} relocation targets, {} code addresses, {} prologues",
            p.module.name,
            ctors.len(),
            exports.len(),
            lazy.len(),
            relocs.len(),
            addresses.len(),
            prologues.len()
        );
        roots.extend(ctors);
        // Exported functions are certain entry points, reached from other
        // modules by symbol rather than by relocation.
        roots.extend(exports);
        // Unresolved imports jump through their GOT slot's lazy value.
        roots.extend(lazy);
        deferred.extend(relocs);
        deferred.extend(addresses);
        deferred.extend(prologues);
    }
    roots.sort_unstable();
    roots.dedup();
    deferred.sort_unstable();
    deferred.dedup();

    // Hooked exports (the NVN bootstrap) and replaced library functions run
    // as host code, which only happens where no translated block exists;
    // exported-function roots and calls would otherwise translate them.
    let call_sites = echora_runtime::bootstrap::hle_call_sites(&placed);
    roots.extend(call_sites.iter().map(|site| site + 4));
    let program_id = inv.packages[pkg]
        .exefs
        .iter()
        .find_map(|module| module.npdm.as_ref()?.program_id.as_deref())
        .and_then(|id| u64::from_str_radix(id, 16).ok());
    let resolution_branch =
        program_id.and_then(|id| echora_runtime::addons::resolution_branch(id, &placed));
    if let Some(branch) = resolution_branch {
        roots.extend([branch.address + 4, branch.target]);
    }
    roots.sort_unstable();
    roots.dedup();
    let host_entries = echora_runtime::bootstrap::hooked_export_addresses(&placed)?
        .into_iter()
        .chain(echora_runtime::bootstrap::hle_function_addresses(&placed))
        .chain(call_sites)
        .chain(resolution_branch.map(|branch| branch.address))
        .collect();
    let start = Instant::now();
    let mut translation =
        discover_with_tables(&regions, &rodata, &roots, &deferred, &host_entries, limit)?;
    // What rtld will leave in the GOT: PLT stubs inlined at their callers
    // call the predicted target's window directly when guest memory agrees.
    translation.got_words = process::predicted_got_words(&placed);
    // ECHORA_DISPATCH_AUDIT=FILE: how discovery resolved every indirect
    // branch of the game (echora_lift::dispatch), written to FILE.
    if let Some(path) = std::env::var_os("ECHORA_DISPATCH_AUDIT") {
        let dispatches = echora_lift::dispatch::audit(&translation);
        std::fs::write(
            &path,
            echora_lift::dispatch::report(&translation, &dispatches),
        )
        .with_context(|| format!("write {}", std::path::Path::new(&path).display()))?;
    }
    Ok(Discovered {
        cache,
        exefs_key,
        placed,
        translation,
        elapsed: start.elapsed(),
    })
}

fn hex_bytes(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `main.rs` of a translation's runner crate. `// EXPECTED` is replaced by
/// the (module, text SHA-256) pairs the translation was made from.
const RUNNER_MAIN: &str = r#"//! Runs a translated program. Generated by `echora lift`.

use std::path::PathBuf;

use anyhow::{Context, bail};
use echora_runtime::runtime::Trap;

// Cargo must relink the host when changing compiler profiles.
const _: Option<&str> = option_env!("ECHORA_HOST_TUNE");

/// Modules and text-segment hashes this translation was made from.
const EXPECTED: &[(&str, &str)] = &[
    // EXPECTED
];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let exefs = PathBuf::from(args.next().context("usage: echora-run EXEFS [MAX_STEPS] [REPORT.json]")?);
    let budget: u64 = match args.next() {
        Some(value) => value.to_string_lossy().parse().context("MAX_STEPS")?,
        None => 1_000_000_000,
    };
    let report_path = args.next().map(PathBuf::from);
    let mut program = echora_runtime::bootstrap::load_program(&exefs, budget)?;
    let loaded: Vec<(String, String)> = program
        .modules
        .iter()
        .map(|p| (p.module.name.clone(), hex(&p.module.text.sha256)))
        .collect();
    let matches = loaded.len() == EXPECTED.len()
        && loaded.iter().zip(EXPECTED).all(|((n, h), (en, eh))| n == en && h == eh);
    if !matches {
        bail!("the ExeFS does not match this translation's build: {loaded:?}");
    }
    echora_translation::install();
    let start = std::time::Instant::now();
    let stop = match program.machine.run_generated(echora_translation::dispatch) {
        Ok(()) => Trap::InvalidState { message: "the runner returned without a guest stop".into() },
        Err(stop) => stop,
    };
    let elapsed = start.elapsed();
    let success = matches!(stop, Trap::Exit { code: 0 });
    let pc = program.machine.core.cpu.pc;
    eprintln!("stop: {stop:?}");
    eprintln!("pc: {pc:#x} {}", program.describe_address(pc).unwrap_or(serde_json::Value::Null));
    eprintln!("steps: {} in {:.2} s", program.machine.core.steps, elapsed.as_secs_f64());
    let on_error = std::env::var_os("ECHORA_RUN_REPORT").is_some_and(|v| v == "on-error");
    if let Some(path) = report_path.filter(|_| !success || !on_error) {
        let report = program.run_report(&stop);
        std::fs::write(&path, serde_json::to_vec_pretty(&report)?)
            .with_context(|| format!("write {}", path.display()))?;
    }
    if !success {
        std::process::exit(2);
    }
    Ok(())
}
"#;

/// Writes `contents` unless the file already holds exactly that; returns
/// whether it wrote.
fn write_if_changed(path: &std::path::Path, contents: &str) -> std::io::Result<bool> {
    if std::fs::read(path).is_ok_and(|old| old == contents.as_bytes()) {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, contents)?;
    Ok(true)
}

/// The input program's ExeFS in `cache`, and where its translation lives.
fn translation_dir(input: &std::path::Path, cache: &std::path::Path) -> Result<(PathBuf, PathBuf)> {
    let source = ContentSource::open(input)?;
    let inv = source.inventory()?;
    let Some(pkg) = inv.program_package else {
        bail!("the input contains no package with an ExeFS");
    };
    let exefs = source.materialize_exefs(&inv, pkg, cache)?;
    let key = inv.packages[pkg]
        .exefs_key
        .as_ref()
        .context("program package has no ExeFS key")?;
    Ok((exefs, cache.join("translations").join(key)))
}

fn lift(
    input: PathBuf,
    cache: Option<PathBuf>,
    limit: usize,
    region_bits: u32,
    prepare_at: Option<&std::path::Path>,
) -> Result<()> {
    use echora_lift::codegen::{EmitOptions, emit_rust_split_to_regions};
    use std::collections::BTreeSet;

    if !(10..=24).contains(&region_bits) {
        bail!("region-bits must be between 10 and 24");
    }
    let d = discover_game(input, cache, &[], limit)?;
    let out = d.cache.join("translations").join(&d.exefs_key);
    if prepare_at.is_some_and(|expected| expected != out) {
        bail!("the input changed during preparation");
    }
    let report = d.translation.report();
    println!(
        "discovered {} instructions in {} blocks ({:.1} s){}",
        report.translated_instructions,
        report.block_count,
        d.elapsed.as_secs_f64(),
        if report.truncated {
            ", truncated at the limit"
        } else {
            ""
        }
    );
    let plt = echora_lift::codegen::plt_report(&d.translation, region_bits);
    println!(
        "PLT stubs: {} found, {} with a predicted GOT word, {} run inline; {} BL sites ({} with a direct window call), {} B sites",
        plt.stubs,
        plt.predicted,
        plt.inlined,
        plt.call_sites,
        plt.direct_call_sites,
        plt.tail_sites
    );
    let calls = echora_lift::codegen::call_report(&d.translation, region_bits);
    println!(
        "BL sites: {}; same-region BL targets: {}; BL targets that are function entries: {} ({} in the caller's region); lifted functions: {} ({} leaves with effect summaries, {} BL sites to them; {} calling functions with transitive summaries, {} BL sites to them)",
        calls.sites,
        calls.same_region,
        calls.function_entries,
        calls.same_region_functions,
        calls.functions,
        calls.leaves,
        calls.leaf_sites,
        calls.summarized_callers,
        calls.summarized_caller_sites
    );
    println!(
        "lifted functions: {} BL targets over the block limit; {} functions hold a jump table; {} instructions in function bodies ({:.0}% of the translation, compiled again as functions)",
        calls.over_limit,
        calls.with_jump_tables,
        calls.function_instructions,
        100.0 * calls.function_instructions as f64 / d.translation.instructions.len().max(1) as f64
    );
    let (runs, operations) = echora_lift::codegen::float_run_report(&d.translation, false);
    let (load_runs, load_operations) = echora_lift::codegen::float_run_report(&d.translation, true);
    println!(
        "float runs (at least {} scalar single-precision operations): {runs}, holding {operations} operations; with S loads in them: {load_runs}, holding {load_operations}",
        echora_lift::codegen::FLOAT_RUN_MINIMUM
    );

    let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../echora-guest")
        .canonicalize()
        .context("locate the echora-guest crate")?;
    let guest = guest.to_string_lossy().into_owned();
    // The SIMD/FP operations generated code reaches through echora-guest's
    // declarations; only the shared library links them.
    let simd = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../echora-simd")
        .canonicalize()
        .context("locate the echora-simd crate")?;
    let simd = simd.to_string_lossy().into_owned();

    // Code generation options: inline-vector, fused-flags,
    // whole-vector-checks, fp-status-locals, window-memory, untagged-blocks,
    // split-ticks and float-runs by default (the set
    // docs/codegen-speed.md measured: vector code about 5x, scalar FP about
    // 2x); ECHORA_LIFT_OPTIONS, comma-separated, replaces them (with
    // structured among the choices, and `flat` for none).
    // The default options (the set docs/codegen-speed.md measured).
    const DEFAULT_OPTIONS: &str = "inline-vector,fused-flags,whole-vector-checks,fp-status-locals,window-memory,untagged-blocks,split-ticks,float-runs";
    let apply = |options: &mut EmitOptions, list: &str| -> Result<()> {
        for option in list
            .split(',')
            .map(str::trim)
            .filter(|option| !option.is_empty())
        {
            match option {
                "structured" => options.structured = true,
                "inline-vector" => options.inline_vector = true,
                "fused-flags" => options.fused_flags = true,
                "whole-vector-checks" => options.whole_vector_checks = true,
                "inline-vector-unary" => options.inline_vector_unary = true,
                "inline-vector-int" => options.inline_vector_int = true,
                "inline-vector-pairwise" => options.inline_vector_pairwise = true,
                "inline-fp-scalar" => options.inline_fp_scalar = true,
                "inline-vector-misc" => options.inline_vector_misc = true,
                "count-fallbacks" => options.count_fallbacks = true,
                "align-windows" => options.align_windows = true,
                "direct-q-pairs" => options.direct_q_pairs = true,
                "vector-float-runs" => options.vector_float_runs = true,
                "fp-status-locals" => options.fp_status_locals = true,
                "window-memory" => options.window_memory = true,
                "dense-dispatch" => options.dense_dispatch = true,
                "untagged-blocks" => options.untagged_blocks = true,
                "split-ticks" => options.split_ticks = true,
                "direct-calls" => options.direct_calls = true,
                "functions" => options.functions = true,
                "function-table" => options.function_table = true,
                "steps-local" => options.steps_local = true,
                "call-summaries" => options.call_summaries = true,
                "transitive-summaries" => options.transitive_summaries = true,
                "call-summaries-audit" => options.call_summaries_audit = true,
                "threaded-successors" => options.threaded_successors = true,
                "cached-stop" => options.cached_stop = true,
                "arm-charges" => options.arm_charges = true,
                "regalloc" => options.regalloc = true,
                "regalloc-loop-inlining" => options.regalloc_loop_inlining = true,
                "regalloc-resume-loops" => options.regalloc_resume_loops = true,
                "regalloc-crates" => options.regalloc_crates = true,
                "regalloc-span-regions" => options.regalloc_span_regions = true,
                "regalloc-resume-returns" => options.regalloc_resume_returns = true,
                "regalloc-indirect-entries" => options.regalloc_indirect_entries = true,
                "regalloc-vector-locals" => options.regalloc_vector_locals = true,
                "regalloc-lazy-pc" => options.regalloc_lazy_pc = true,
                "regalloc-split-capped" => options.regalloc_split_capped = true,
                "shared-reloads" => options.shared_reloads = true,
                "direct-call-regs" => options.direct_call_regs = true,
                "forward-dispatch" => options.forward_dispatch = true,
                "regalloc-return-entries" => options.regalloc_return_entries = true,
                "regalloc-summarized-entries" => options.regalloc_summarized_entries = true,
                "deferred-charges" => options.deferred_charges = true,
                "stub-windows" => options.stub_windows = true,
                "float-runs" => options.float_runs = true,
                "float-run-loads" => options.float_run_loads = true,
                "window-calls" => options.window_calls = true,
                "window-call-early-exits" => options.window_call_early_exits = true,
                "window-calls-audit" => options.window_calls_audit = true,
                "long-windows" => options.long_windows = true,
                "known-returns" => options.known_returns = true,
                "cold-fp-exact" => options.cold_fp_exact = true,
                "hoist-fp-mode" => options.hoist_fp_mode = true,
                "mxcsr-groups" => options.mxcsr_groups = true,
                "special-lanes" => options.special_lanes = true,
                "shared-float-tests" => options.shared_float_tests = true,
                "flat" => {}
                other => bail!("unknown ECHORA_LIFT_OPTIONS entry {other:?}"),
            }
        }
        Ok(())
    };
    // ECHORA_LIFT_OPTIONS_REGIONS: region ids as in the crate names
    // (gen-r-<id>), comma-separated, as the value or in the file it names.
    // Those regions get the defaults plus ECHORA_LIFT_OPTIONS; every other
    // region the defaults alone, byte for byte as without the variable (so
    // only the listed regions rebuild). Without it, ECHORA_LIFT_OPTIONS
    // replaces the defaults for every region, as before.
    let listed_regions: BTreeSet<u64> = match std::env::var("ECHORA_LIFT_OPTIONS_REGIONS") {
        Ok(value) => {
            let text = if std::path::Path::new(value.trim()).is_file() {
                std::fs::read_to_string(value.trim())
                    .with_context(|| format!("read {}", value.trim()))?
            } else {
                value
            };
            text.split([',', '\n', ' '])
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .map(|id| {
                    u64::from_str_radix(id.trim_start_matches("gen-r-"), 16)
                        .with_context(|| format!("region id {id:?} in ECHORA_LIFT_OPTIONS_REGIONS"))
                })
                .collect::<Result<_>>()?
        }
        Err(_) => BTreeSet::new(),
    };
    // ECHORA_LIFT_REPORT (comma-separated): extra reports on the lift.
    // `vector-float`: what keeps vector float operations out of runs
    // (`echora_lift::vector_float_report`), over the regions of
    // ECHORA_LIFT_OPTIONS_REGIONS when that is set, weighted by window when
    // ECHORA_LIFT_REPORT_WEIGHTS names a file of `WEIGHT REGIONHEX
    // run_window_NAME` lines. `sizes`: every emitted crate's Rust bytes,
    // functions and largest function (`echora_lift::size_report`), the
    // largest printed and all of them in `lift-sizes.txt`. `helpers`: the
    // operations still emitted as helper calls, by helper and form.
    let reports = std::env::var("ECHORA_LIFT_REPORT").unwrap_or_default();
    let size_report = reports
        .split(',')
        .map(str::trim)
        .any(|report| report == "sizes");
    if reports
        .split(',')
        .map(str::trim)
        .any(|report| report == "vector-float")
    {
        let weights = match std::env::var("ECHORA_LIFT_REPORT_WEIGHTS") {
            Ok(path) => {
                let text = std::fs::read_to_string(path.trim())
                    .with_context(|| format!("read {}", path.trim()))?;
                Some(
                    echora_lift::vector_float_report::parse_weights(&text)
                        .map_err(|error| anyhow::anyhow!("ECHORA_LIFT_REPORT_WEIGHTS: {error}"))?,
                )
            }
            Err(_) => None,
        };
        let report = echora_lift::vector_float_report::vector_float_report(
            &d.translation,
            region_bits,
            (!listed_regions.is_empty()).then_some(&listed_regions),
            weights.as_ref(),
        );
        print!("{report}");
    }
    let mut options = EmitOptions::default();
    let mut listed_options = EmitOptions::default();
    let extra = std::env::var("ECHORA_LIFT_OPTIONS").ok();
    if listed_regions.is_empty() {
        apply(&mut options, extra.as_deref().unwrap_or(DEFAULT_OPTIONS))?;
        listed_options = options;
    } else {
        apply(&mut options, DEFAULT_OPTIONS)?;
        apply(&mut listed_options, DEFAULT_OPTIONS)?;
        // ECHORA_LIFT_OPTIONS_OTHERS: added to every region, listed or not.
        if let Ok(others) = std::env::var("ECHORA_LIFT_OPTIONS_OTHERS") {
            apply(&mut options, &others)?;
            apply(&mut listed_options, &others)?;
        }
        apply(&mut listed_options, extra.as_deref().unwrap_or(""))?;
        println!(
            "per-region options: {} regions (ECHORA_LIFT_OPTIONS_REGIONS) get the defaults plus {:?}; the others the defaults ({DEFAULT_OPTIONS})",
            listed_regions.len(),
            extra.as_deref().unwrap_or("")
        );
    }
    // ECHORA_REGALLOC_CRATE_BYTES: with regalloc-crates, the bytes of Rust
    // per region crate (default echora_lift::codegen::REGALLOC_CRATE_BYTES).
    if let Ok(bytes) = std::env::var("ECHORA_REGALLOC_CRATE_BYTES") {
        let bytes: usize = bytes
            .trim()
            .parse()
            .with_context(|| format!("ECHORA_REGALLOC_CRATE_BYTES {bytes:?}"))?;
        options.regalloc_crate_bytes = bytes;
        listed_options.regalloc_crate_bytes = bytes;
    }
    // ECHORA_REGALLOC_FUNCTION_BYTES limits structured bodies and their
    // match fallbacks. Only structured bodies can use regalloc-split-capped.
    // The default is echora_lift::codegen::FUNCTION_BYTES.
    if let Ok(bytes) = std::env::var("ECHORA_REGALLOC_FUNCTION_BYTES") {
        let bytes: usize = bytes
            .trim()
            .parse()
            .with_context(|| format!("ECHORA_REGALLOC_FUNCTION_BYTES {bytes:?}"))?;
        options.regalloc_function_bytes = bytes;
        listed_options.regalloc_function_bytes = bytes;
    }
    // ECHORA_REGALLOC_SPLIT_BLOCK_LIMIT: with regalloc-split-capped, the
    // blocks a lifted function may hold (default
    // echora_lift::codegen::REGALLOC_SPLIT_BLOCK_LIMIT; 1024 splits only
    // the functions regalloc alone lifts).
    if let Ok(blocks) = std::env::var("ECHORA_REGALLOC_SPLIT_BLOCK_LIMIT") {
        let blocks: usize = blocks
            .trim()
            .parse()
            .with_context(|| format!("ECHORA_REGALLOC_SPLIT_BLOCK_LIMIT {blocks:?}"))?;
        options.regalloc_split_block_limit = blocks;
        listed_options.regalloc_split_block_limit = blocks;
    }
    // The blocks each window runs, as the emission decides (long windows
    // also run blocks of other windows).
    let windows = echora_lift::codegen::window_blocks(&d.translation, region_bits, &|region| {
        echora_lift::codegen::long_windows_on(if listed_regions.contains(&region) {
            &listed_options
        } else {
            &options
        })
    });
    if echora_lift::codegen::long_windows_on(&options)
        || echora_lift::codegen::long_windows_on(&listed_options)
    {
        let (extended, blocks, instructions) =
            echora_lift::codegen::window_extension_report(&d.translation, &windows);
        println!(
            "long windows: {extended} windows also run {blocks} blocks ({instructions} instructions, {:.1}% of the translation) of other windows",
            100.0 * instructions as f64 / d.translation.instructions.len().max(1) as f64
        );
    }
    if echora_lift::codegen::window_calls_on(&options)
        || echora_lift::codegen::window_calls_on(&listed_options)
    {
        // The regions that make window calls, as the emission decides.
        let active = |pc: u64| {
            let region = pc >> region_bits;
            let options = if listed_regions.contains(&region) {
                &listed_options
            } else {
                &options
            };
            echora_lift::codegen::window_calls_on(options)
                .then_some(options.window_call_early_exits)
        };
        let calls = echora_lift::codegen::window_call_report(
            &d.translation,
            region_bits,
            &active,
            &windows,
        );
        println!(
            "window calls: {} BL targets with summaries in {} windows ({} of them leaving early; {} more would with window-call-early-exits); {} of {} BL sites call them ({} in the caller's region)",
            calls.targets,
            calls.windows,
            calls.early_exit_targets,
            calls.early_exit_only_targets - calls.early_exit_targets,
            calls.summarized_sites,
            calls.sites,
            calls.same_region_sites
        );
    }

    // `helpers`: the operations each region's options still emit as helper
    // calls, by helper and form (`echora_lift::codegen::helper_report`),
    // weighted as `vector-float` is.
    if reports
        .split(',')
        .map(str::trim)
        .any(|report| report == "helpers")
    {
        let weights = match std::env::var("ECHORA_LIFT_REPORT_WEIGHTS") {
            Ok(path) => {
                let text = std::fs::read_to_string(path.trim())
                    .with_context(|| format!("read {}", path.trim()))?;
                Some(
                    echora_lift::vector_float_report::parse_weights(&text)
                        .map_err(|error| anyhow::anyhow!("ECHORA_LIFT_REPORT_WEIGHTS: {error}"))?,
                )
            }
            Err(_) => None,
        };
        print!(
            "{}",
            echora_lift::codegen::helper_report(
                &d.translation,
                region_bits,
                options,
                listed_options,
                &listed_regions,
                weights.as_ref(),
            )
        );
    }

    let start = Instant::now();
    let mut crate_sizes = Vec::new();
    let mut regions = Vec::new();
    let (mut written, mut source_bytes) = (0usize, 0u64);
    let root = emit_rust_split_to_regions(
        &d.translation,
        region_bits,
        options,
        listed_options,
        &listed_regions,
        &mut |region, source, total| {
            let dir = out.join("regions").join(format!("{region:x}"));
            let manifest = format!(
                "[package]\nname = \"gen-r-{region:x}\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
             [dependencies]\nechora-guest = {{ path = {guest:?} }}\n"
            );
            write_if_changed(&dir.join("Cargo.toml"), &manifest)?;
            source_bytes += source.len() as u64;
            if size_report {
                crate_sizes.push(echora_lift::size_report::crate_size(region, &source));
            }
            written += usize::from(write_if_changed(&dir.join("src/lib.rs"), &source)?);
            regions.push(region);
            if prepare_at.is_some() {
                println!("{}lifted {} of {total}", prepare::PREFIX, regions.len());
            }
            Ok::<(), std::io::Error>(())
        },
    )?;
    let emit_time = start.elapsed();
    if size_report {
        let all = echora_lift::size_report::SizeReport {
            crates: crate_sizes,
            top: usize::MAX,
        };
        std::fs::write(out.join("lift-sizes.txt"), all.to_string())
            .context("write lift-sizes.txt")?;
        let report = echora_lift::size_report::SizeReport {
            crates: all.crates,
            top: 30,
        };
        print!("{report}");
        println!("(every crate in {})", out.join("lift-sizes.txt").display());
    }
    let capped = echora_lift::codegen::take_capped_functions();
    if !capped.is_empty() {
        let list: Vec<String> = capped
            .iter()
            .map(|(entry, cap)| format!("{entry:#x} ({cap})"))
            .collect();
        println!(
            "regalloc: {} functions over the size caps ({} instructions, {} bytes of Rust) left to the windows: {}",
            capped.len(),
            echora_lift::codegen::FUNCTION_INSTRUCTIONS,
            echora_lift::codegen::FUNCTION_BYTES,
            list.join(", ")
        );
    }
    let split = echora_lift::codegen::take_split_functions();
    if !split.is_empty() {
        let list: Vec<String> = split.iter().map(|entry| format!("{entry:#x}")).collect();
        println!(
            "regalloc: {} functions over the size caps run in structured pieces: {}",
            split.len(),
            list.join(", ")
        );
    }
    if !listed_regions.is_empty() {
        let emitted: BTreeSet<u64> = regions.iter().copied().collect();
        let (present, missing): (Vec<u64>, Vec<u64>) = listed_regions
            .iter()
            .partition(|region| emitted.contains(region));
        let names = |list: &[u64]| {
            list.iter()
                .map(|region| format!("gen-r-{region:x}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        println!("regions with the listed options: {}", names(&present));
        if !missing.is_empty() {
            println!("listed regions that do not exist: {}", names(&missing));
        }
    }

    // Remove regions that no longer exist.
    if let Ok(entries) = std::fs::read_dir(out.join("regions")) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if u64::from_str_radix(&name, 16).map_or(true, |r| !regions.contains(&r)) {
                std::fs::remove_dir_all(entry.path())?;
            }
        }
    }

    // Regions are linked into a few shared libraries ("bundles"), each well
    // under the 2 GiB that x86-64 code can span with 32-bit relative
    // references (and that a Windows image may occupy). The dispatcher
    // reaches each region through its bundle's re-export.
    let mut dispatch = format!(
        "[package]\nname = \"echora-translation\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
         [dependencies]\nechora-guest = {{ path = {guest:?} }}\n"
    );
    // One shared library holds the guest crate, so the bundles and the
    // runner share a single copy of its state (the window table above all).
    // It lives here rather than as a dylib of echora-guest itself, which
    // would collide with the guest's ordinary build in Echora's workspace.
    write_if_changed(
        &out.join("guest/Cargo.toml"),
        &format!(
            "[package]\nname = \"echora-guest-shared\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
             [lib]\ncrate-type = [\"dylib\"]\n\n\
             [dependencies]\nechora-guest = {{ path = {guest:?} }}\nechora-simd = {{ path = {simd:?} }}\n"
        ),
    )?;
    write_if_changed(
        &out.join("guest/src/lib.rs"),
        "// Generated. Keep this file local.\npub use echora_guest::*;\nextern crate echora_simd;\n",
    )?;
    write_if_changed(
        &out.join("guest/build.rs"),
        &layout::link_script("libechora_guest_shared.so", "../layout"),
    )?;
    let mut imports = String::new();
    let bundles: Vec<&[u64]> = regions.chunks(BUNDLE_REGIONS).collect();
    for (index, members) in bundles.iter().enumerate() {
        let mut manifest = format!(
            "[package]\nname = \"echora-bundle-{index}\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
             [lib]\ncrate-type = [\"dylib\"]\n\n\
             [dependencies]\nechora-guest = {{ path = {guest:?} }}\n\
             echora-guest-shared = {{ path = \"../../guest\" }}\n"
        );
        // Linking the shared guest library keeps the guest crate out of
        // each bundle.
        let mut exports = String::from(
            "// Generated. Keep this file local.\nextern crate echora_guest_shared;\n",
        );
        for region in *members {
            manifest.push_str(&format!(
                "gen-r-{region:x} = {{ path = \"../../regions/{region:x}\" }}\n"
            ));
            exports.push_str(&format!("pub use gen_r_{region:x};\n"));
            imports.push_str(&format!("use echora_bundle_{index}::gen_r_{region:x};\n"));
        }
        let dir = out.join("bundles").join(index.to_string());
        write_if_changed(&dir.join("Cargo.toml"), &manifest)?;
        write_if_changed(&dir.join("src/lib.rs"), &exports)?;
        write_if_changed(
            &dir.join("build.rs"),
            &layout::link_script(&format!("libechora_bundle_{index}.so"), "../../layout"),
        )?;
        dispatch.push_str(&format!(
            "echora-bundle-{index} = {{ path = \"../bundles/{index}\" }}\n"
        ));
    }
    if let Ok(entries) = std::fs::read_dir(out.join("bundles")) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.parse::<usize>().map_or(true, |i| i >= bundles.len()) {
                std::fs::remove_dir_all(entry.path())?;
            }
        }
    }
    write_if_changed(&out.join("dispatch/Cargo.toml"), &dispatch)?;
    write_if_changed(&out.join("dispatch/src/lib.rs"), &(imports + &root))?;

    // The runner: boots the process, checks it is the build this
    // translation was made from, and runs it.
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../echora-runtime")
        .canonicalize()
        .context("locate the echora-runtime crate")?;
    let expected: String = d
        .placed
        .iter()
        .map(|p| {
            format!(
                "    ({:?}, {:?}),\n",
                p.module.name,
                hex_bytes(&p.module.text.sha256)
            )
        })
        .collect();
    write_if_changed(
        &out.join("runner/Cargo.toml"),
        &format!(
            "[package]\nname = \"echora-run\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n\
             [dependencies]\nanyhow = \"1\"\nserde_json = \"1\"\n\
             echora-runtime = {{ path = {:?} }}\n\
             echora-translation = {{ path = \"../dispatch\" }}\n",
            runtime.to_string_lossy()
        ),
    )?;
    // With count-fallbacks, the runner prints the helper fallback counts
    // when the run returns, and every ECHORA_FALLBACK_COUNTS_EVERY seconds
    // if that is set (a run that is killed returns nothing).
    let mut runner_main = RUNNER_MAIN.replace("    // EXPECTED\n", &expected);
    if options.count_fallbacks || (!listed_regions.is_empty() && listed_options.count_fallbacks) {
        runner_main = runner_main
            .replacen(
                "    let start = std::time::Instant::now();\n",
                "    if let Some(seconds) = std::env::var(\"ECHORA_FALLBACK_COUNTS_EVERY\")\n        .ok()\n        .and_then(|value| value.parse::<u64>().ok())\n    {\n        std::thread::spawn(move || loop {\n            std::thread::sleep(std::time::Duration::from_secs(seconds.max(1)));\n            echora_translation::print_fallback_counts();\n        });\n    }\n    let start = std::time::Instant::now();\n",
                1,
            )
            .replacen(
                "    let elapsed = start.elapsed();\n",
                "    let elapsed = start.elapsed();\n    echora_translation::print_fallback_counts();\n",
                1,
            );
    }
    write_if_changed(&out.join("runner/src/main.rs"), &runner_main)?;
    write_if_changed(
        &out.join("runner/build.rs"),
        &layout::link_script("echora-run", "../layout"),
    )?;
    // Order files of `echora layout`; the build scripts watch this directory.
    std::fs::create_dir_all(layout::layout_dir(&out))?;
    // Generated code is compiled at a moderate level; the guest crate, the
    // runtime it calls into and the runtime's AV1 decoder (several times
    // slower at level 1) get full optimization.
    // The runtime's own crates (renderer, translator, decoders) at full
    // optimization too; the region crates and echora-guest's dependencies
    // are left as they are (changing those rebuilds every region).
    // `rpath` lets the runner find the bundles and the shared guest crate.
    // One codegen unit per crate: with a thousand region crates sharing the
    // cores, total CPU time decides the build, and splitting a region costs
    // CPU without helping it (its windows reach each other only through
    // function pointers). The three fully optimized crates keep the default.
    write_if_changed(
        &out.join("Cargo.toml"),
        "[workspace]\nresolver = \"3\"\nmembers = [\"guest\", \"dispatch\", \"runner\", \"bundles/*\", \"regions/*\"]\n\n\
         [profile.release]\nopt-level = 1\ncodegen-units = 1\nrpath = true\n\n\
         [profile.release.package.echora-guest]\nopt-level = 3\ncodegen-units = 16\n\n\
         [profile.release.package.echora-runtime]\nopt-level = 3\ncodegen-units = 16\n\n\
         [profile.release.package.rav1d]\nopt-level = 3\ncodegen-units = 16\n\n\
         [profile.release.package.echora-gpu]\nopt-level = 3\n\n[profile.release.package.echora-shader]\nopt-level = 3\n\n[profile.release.package.echora-shader-abi]\nopt-level = 3\n\n[profile.release.package.echora-simd]\nopt-level = 3\n\n[profile.release.package.echora-av1]\nopt-level = 3\n\n[profile.release.package.echora-audio]\nopt-level = 3\n\n[profile.release.package.echora-loader]\nopt-level = 3\n\n[profile.release.package.echora-nup]\nopt-level = 3\n\n[profile.release.package.ash]\nopt-level = 3\n\n[profile.release.package.astc-decode]\nopt-level = 3\n\n[profile.release.package.miniz_oxide]\nopt-level = 3\n\n[profile.release.package.zstd]\nopt-level = 3\n\n[profile.release.package.unsafe-libopus]\nopt-level = 3\n\n[profile.release.package.sha2]\nopt-level = 3\n",
    )?;
    // Linking the bundles as shared libraries needs the standard library
    // linked dynamically too; on Unix the runner records where it lives.
    let mut flags = vec!["-C".to_owned(), "prefer-dynamic".to_owned()];
    if cfg!(unix) {
        let libdir =
            std::process::Command::new(std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into()))
                .args(["--print", "target-libdir"])
                .output()
                .context("run rustc --print target-libdir")?;
        let libdir = String::from_utf8_lossy(&libdir.stdout).trim().to_owned();
        flags.push("-C".into());
        flags.push(format!("link-arg=-Wl,-rpath,{libdir}"));
    }
    // The translation is built on the machine that runs it, so it is
    // compiled for that processor (on x86-64: FMA for FMLA and FMADD
    // instead of a call to the dispatching `fmaf`, BMI2, LZCNT, AVX2);
    // ECHORA_TARGET_CPU names another (`x86-64` for the baseline).
    let target_cpu = std::env::var("ECHORA_TARGET_CPU").unwrap_or_else(|_| "native".into());
    flags.push("-C".into());
    flags.push(format!("target-cpu={target_cpu}"));
    // align-windows: every function 64-byte aligned, so code added or
    // removed elsewhere does not move a window's loops within their 64-byte
    // fetch lines (the speed of a hot loop can change by a third with
    // that position; docs/codegen-speed.md). It is a build flag: the
    // emission is unchanged, and it applies to every crate of the build,
    // listed regions or not.
    if options.align_windows || (!listed_regions.is_empty() && listed_options.align_windows) {
        flags.push("-C".into());
        flags.push("llvm-args=-align-all-functions=6".into());
    }
    let config = format!("[build]\nrustflags = {flags:?}\n");
    write_if_changed(&out.join(".cargo/config.toml"), &config)?;
    std::fs::write(
        out.join("translation-report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!(
        "wrote {} region crates ({:.1} MiB of Rust, {written} changed) in {:.1} s",
        regions.len(),
        source_bytes as f64 / f64::from(1 << 20),
        emit_time.as_secs_f64()
    );
    println!("translation: {}", out.display());
    Ok(())
}

/// Regions per shared library: about 500 MB of code each at the current
/// code size, far from the 2 GiB limit.
const BUNDLE_REGIONS: usize = 192;

fn analyze(
    input: PathBuf,
    cache: Option<PathBuf>,
    seed: &[String],
    limit: usize,
    report_path: Option<&std::path::Path>,
) -> Result<()> {
    let Discovered {
        placed,
        translation,
        elapsed,
        ..
    } = discover_game(input, cache, seed, limit)?;
    let report = translation.report();
    println!(
        "discovered {} instructions in {} blocks ({:.1} s){}",
        report.translated_instructions,
        report.block_count,
        elapsed.as_secs_f64(),
        if report.truncated {
            ", truncated at the limit"
        } else {
            ""
        }
    );
    println!(
        "jump tables {} ({} targets), unresolved indirect targets {}",
        report.jump_tables,
        report.jump_table_targets,
        report.unresolved_targets.len()
    );
    for p in &placed {
        let range = p.text_range();
        let covered = translation.instructions.range(range.clone()).count();
        let total = (range.end - range.start) / 4;
        println!(
            "  {:<8} {covered:>9} of {total:>9} text words ({:.1}%)",
            p.module.name,
            covered as f64 * 100.0 / total as f64
        );
    }
    let mut by_mnemonic = std::collections::BTreeMap::<String, usize>::new();
    for site in &report.unsupported {
        let m = site
            .disassembly
            .split_whitespace()
            .next()
            .unwrap_or("?")
            .to_owned();
        *by_mnemonic.entry(m).or_default() += 1;
    }
    let mut ranked: Vec<_> = by_mnemonic.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    println!(
        "undefined (UDF) sites: {} (translated as undefined-instruction stops)",
        report.undefined_instructions
    );
    println!(
        "unsupported: {} sites, {} mnemonics",
        report.unsupported_instructions,
        ranked.len()
    );
    for (m, n) in ranked.iter().take(25) {
        println!("  {n:>8}  {m}");
    }
    if let Some(path) = report_path {
        std::fs::write(path, serde_json::to_vec_pretty(&report)?)
            .with_context(|| format!("write {}", path.display()))?;
    }
    Ok(())
}

fn print_mod0(m: &echora_loader::NsoModule) {
    let Some(info) = &m.mod0 else {
        println!("  MOD0   absent");
        return;
    };
    println!(
        "  MOD0   at {:#x}, bss {:#x}..{:#x}, unwind {:#x} bytes",
        info.memory_offset,
        info.bss_start,
        info.bss_end,
        info.unwind_end - info.unwind_start
    );
    let Some(d) = &info.dynamic else {
        println!("  dynamic absent");
        return;
    };
    print!("  dynamic {} entries", d.entries.len());
    if let Some(name) = &d.soname {
        print!(", soname {name}");
    }
    if !d.needed_libraries.is_empty() {
        print!(", needs {}", d.needed_libraries.join(" "));
    }
    println!();
    if let Some(t) = &d.symbol_table {
        let hashes = match (t.has_sysv_hash, t.has_gnu_hash) {
            (true, true) => "SysV+GNU",
            (true, false) => "SysV",
            (false, true) => "GNU only",
            (false, false) => "none",
        };
        println!(
            "  symbols {} ({} defined, {} undefined), hash {hashes}",
            t.count.map_or("?".into(), |c| c.to_string()),
            t.defined_count.unwrap_or(0),
            t.undefined_count.unwrap_or(0)
        );
    }
    for r in &d.relocation_tables {
        let types: Vec<_> = r.types.iter().map(|(t, n)| format!("{t}x{n}")).collect();
        println!(
            "  {:<12} {} entries  types {}",
            r.kind,
            r.count,
            types.join(" ")
        );
    }
    if let Some(a) = &d.init_array {
        println!("  init_array {} entries", a.count);
    }
}

fn hex_prefix(id: &[u8; 32]) -> String {
    id[..20].iter().map(|b| format!("{b:02x}")).collect()
}

fn print_inventory(inv: &ContentInventory) {
    println!("source:  {} ({})", inv.path.display(), inv.source);
    for p in &inv.packages {
        let v = p.version;
        println!(
            "package {}: {:?} {} version {v} ({}.{}.{}){}{}",
            p.index,
            p.kind,
            p.title_id.as_deref().unwrap_or("unknown-title"),
            v >> 16,
            (v >> 8) & 0xff,
            v & 0xff,
            p.display_version
                .as_deref()
                .map(|d| format!(", display {d}"))
                .unwrap_or_default(),
            if p.standalone_update {
                ", standalone update"
            } else {
                ""
            },
        );
        if let Some(name) = &p.title_name {
            println!("  title:    {name}");
        }
        if let Some(id) = p.main_build_id() {
            println!("  build id: {id}");
        }
        for m in &p.exefs {
            let detail = match (&m.nso, &m.npdm) {
                (Some(n), _) => format!(
                    "NSO flags {:#x}, text {:#x} rodata {:#x} data {:#x} bss {:#x}",
                    n.flags,
                    n.text.memory_size,
                    n.rodata.memory_size,
                    n.data.memory_size,
                    n.bss_size
                ),
                (_, Some(n)) => format!(
                    "NPDM {} program {}",
                    n.name,
                    n.program_id.as_deref().unwrap_or("?")
                ),
                _ => String::new(),
            };
            println!(
                "  exefs/{:<10} {:>10}  {}  {detail}",
                m.name,
                m.size,
                &m.sha256[..16]
            );
        }
        if let Some(r) = &p.romfs {
            println!(
                "  romfs:    {} files, {:.2} GiB",
                r.files,
                r.bytes as f64 / f64::from(1 << 30)
            );
        }
    }
    if let Some(p) = inv.program_package {
        println!("program package: {p}");
    }
    for n in &inv.notes {
        println!("note: {n}");
    }
}

#[cfg(test)]
mod tests {
    use super::graphics_defaults;
    use std::process::Command;

    #[test]
    fn runner_graphics_defaults_preserve_overrides() {
        let mut defaults = Command::new("echora-run");
        graphics_defaults(&mut defaults, |_| false);
        let value = |key: &str| {
            defaults
                .get_envs()
                .find(|(name, _)| name == &key)
                .and_then(|(_, value)| value)
                .and_then(|value| value.to_str())
        };
        assert_eq!(value("ECHORA_GPU"), Some("1"));
        assert_eq!(value("EDEN_NX2_TENSOR"), Some("1"));
        assert_eq!(
            value("vk_require_astc"),
            cfg!(target_os = "linux").then_some("true")
        );

        let mut explicit = Command::new("echora-run");
        graphics_defaults(&mut explicit, |_| true);
        assert_eq!(explicit.get_envs().count(), 0);
    }
}
