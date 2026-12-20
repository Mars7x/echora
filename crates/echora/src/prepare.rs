//! `echora prepare`: everything between a game and a runnable translation,
//! so the launcher can set the game up with one command. It lifts the game
//! and builds the runner, and reports its progress on stdout in lines a
//! front end can follow:
//!
//! ```text
//! echora-prepare: step lift
//! echora-prepare: lifted 340 of 1111
//! echora-prepare: step build
//! echora-prepare: built 340 of 1111
//! echora-prepare: ready
//! ```

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};

/// The prefix of every progress line.
pub const PREFIX: &str = "echora-prepare: ";

/// Written into a translation once its runner is built; names the `echora`
/// binary that prepared it, so a new build of Echora prepares it again.
const STAMP: &str = "prepared";

/// Identifies the running `echora` binary by size and modification time.
pub fn binary_identity() -> String {
    let meta = std::env::current_exe().and_then(std::fs::metadata);
    match meta {
        Ok(meta) => {
            let modified = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            format!("{} {modified}\n", meta.len())
        }
        Err(_) => String::new(),
    }
}

pub fn runner_path(translation: &Path) -> PathBuf {
    translation
        .join("target/release/echora-run")
        .with_extension(std::env::consts::EXE_EXTENSION)
}

/// Whether the translation's runner was prepared by this build of Echora.
/// Hand-built runners are still available through the direct run command.
pub fn is_ready(translation: &Path) -> bool {
    runner_path(translation).is_file()
        && std::fs::read_to_string(translation.join(STAMP))
            .is_ok_and(|stamp| !stamp.is_empty() && stamp == binary_identity())
}

pub fn mark_ready(translation: &Path) -> Result<()> {
    std::fs::write(translation.join(STAMP), binary_identity())
        .context("record the prepared translation")
}

pub fn step(name: &str) {
    println!("{PREFIX}step {name}");
}

/// `cargo`, from `PATH` or rustup's default location (a launcher started
/// from the desktop may not have `~/.cargo/bin` on its `PATH`).
pub(super) fn cargo() -> PathBuf {
    if let Some(cargo) = std::env::var_os("CARGO") {
        return cargo.into();
    }
    let on_path = Command::new("cargo")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !on_path {
        let home = std::env::var_os("CARGO_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")));
        if let Some(cargo) = home.map(|h| h.join("bin/cargo")).filter(|c| c.is_file()) {
            return cargo;
        }
    }
    "cargo".into()
}

/// Use available memory as well as logical CPUs to choose build parallelism.
pub fn default_jobs() -> usize {
    let cpus = std::thread::available_parallelism().map_or(1, usize::from);
    jobs_for_memory(cpus, available_memory())
}

fn jobs_for_memory(cpus: usize, available: Option<u64>) -> usize {
    const GIB: u64 = 1 << 30;
    const RESERVE: u64 = 4 * GIB;
    // Several large translated regions exceed 4 GiB of compiler RSS.
    const PER_JOB: u64 = 5 * GIB;
    let jobs = available.map_or(1, |bytes| bytes.saturating_sub(RESERVE) / PER_JOB);
    cpus.min(usize::try_from(jobs).unwrap_or(usize::MAX)).max(1)
}

#[cfg(target_os = "linux")]
fn available_memory() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = info
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?
        .split_ascii_whitespace()
        .next()?
        .parse()
        .ok()?;
    kib.checked_mul(1024)
}

#[cfg(windows)]
fn available_memory() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: the structure is writable and declares its required size.
    #[allow(unsafe_code)]
    let success = unsafe { GlobalMemoryStatusEx(&mut status) };
    (success != 0).then_some(status.ullAvailPhys)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn available_memory() -> Option<u64> {
    None
}

/// Whether a cargo JSON message reports a region crate as built.
pub fn built_region(message: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(message) else {
        return false;
    };
    value["reason"] == "compiler-artifact"
        && value["target"]["name"]
            .as_str()
            .is_some_and(|name| name.starts_with("gen_r_"))
}

// Hold this lock across spawn and registration so a launcher's EOF
// always finds the child, including during the transition between phases.
static ACTIVE: Mutex<Option<u32>> = Mutex::new(None);

fn start(command: &mut Command) -> std::io::Result<Child> {
    let mut active = ACTIVE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let child = command.stdin(Stdio::null()).spawn()?;
    *active = Some(child.id());
    Ok(child)
}

fn wait(child: &mut Child) -> std::io::Result<ExitStatus> {
    let result = child.wait();
    *ACTIVE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    result
}

/// A separate process releases the entire discovery graph and the
/// allocator's retained pages before we choose a job count and start
/// rustc. Pass progress and errors directly through the current pipes.
pub fn lift(input: &Path, cache: &Path, translation: &Path) -> Result<bool> {
    let mut child = start(
        Command::new(std::env::current_exe()?)
            .arg("lift")
            .arg("--cache")
            .arg(std::path::absolute(cache)?)
            .arg("--prepare-at")
            .arg(std::path::absolute(translation)?)
            .arg("--")
            .arg(input),
    )
    .context("start the translation")?;
    Ok(wait(&mut child)?.success())
}

/// Ends the preparation once standard input closes: the launcher keeps it
/// open, so a launcher that quits or is killed stops the build with it
/// instead of leaving an hour of compiling behind.
pub fn stop_with_stdin() {
    std::thread::spawn(|| {
        let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        let active = ACTIVE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pid) = *active {
            let _ = if cfg!(windows) {
                Command::new("taskkill")
                    .args(["/T", "/F", "/PID", &pid.to_string()])
                    .status()
            } else {
                Command::new("kill").arg(pid.to_string()).status()
            };
        }
        std::process::exit(1);
    });
}

/// Builds the runner in `translation`, reporting each region crate built.
pub fn build(translation: &Path, jobs: usize) -> Result<()> {
    let regions = std::fs::read_dir(translation.join("regions"))
        .context("read the translation's regions")?
        .count();
    let mut child = start(
        Command::new(cargo())
            .args(["build", "--release", "-p", "echora-run"])
            .args(["-j", &jobs.to_string()])
            .args(["--message-format", "json-render-diagnostics"])
            .current_dir(translation)
            .stdout(Stdio::piped()),
    )
    .context("start cargo (is Rust installed?)")?;
    let stdout = child.stdout.take().context("cargo's output")?;
    let mut built = 0;
    println!("{PREFIX}built 0 of {regions}");
    for line in BufReader::new(stdout).lines() {
        if built_region(&line?) {
            built += 1;
            println!("{PREFIX}built {built} of {regions}");
        }
    }
    let status = wait(&mut child)?;
    if !status.success() {
        bail!("building the translation failed ({status})");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_artifacts_count_and_others_do_not() {
        let region =
            r#"{"reason":"compiler-artifact","target":{"name":"gen_r_7100ea"},"fresh":true}"#;
        let runtime = r#"{"reason":"compiler-artifact","target":{"name":"echora_runtime"}}"#;
        let script = r#"{"reason":"build-script-executed","package_id":"gen_r_1"}"#;
        assert!(built_region(region));
        assert!(!built_region(runtime));
        assert!(!built_region(script));
        assert!(!built_region("   Compiling gen_r_7100ea"));
    }

    #[test]
    fn a_translation_needs_its_runner_and_this_builds_stamp() {
        let dir = std::env::temp_dir().join(format!("echora-prepare-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("target/release")).unwrap();
        assert!(!is_ready(&dir));
        std::fs::write(runner_path(&dir), b"").unwrap();
        assert!(!is_ready(&dir), "an unstamped runner might be stale");
        mark_ready(&dir).unwrap();
        assert!(is_ready(&dir));
        std::fs::write(dir.join(STAMP), "another build\n").unwrap();
        assert!(!is_ready(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn jobs_reserve_memory_and_respect_the_cpu_limit() {
        const GIB: u64 = 1 << 30;
        assert_eq!(jobs_for_memory(16, Some(8 * GIB)), 1);
        assert_eq!(jobs_for_memory(16, Some(24 * GIB)), 4);
        assert_eq!(jobs_for_memory(2, Some(64 * GIB)), 2);
        assert_eq!(jobs_for_memory(16, None), 1);
    }

    #[cfg(windows)]
    #[test]
    fn windows_reports_available_physical_memory() {
        assert!(available_memory().is_some_and(|bytes| bytes > 0));
    }
}
