//! Profile-guided optimization of a prepared translation's host crates.
//!
//! Global RUSTFLAGS would also rebuild every translated region and would
//! instrument the guest while collecting the profile. Cargo's compiler
//! wrapper lets us select the three host crates. Their `option_env!` reads
//! give Cargo a dependency on the exact flag, including when it disappears.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};

use crate::prepare;

const FLAG: &str = "ECHORA_HOST_TUNE";

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub(super) enum Mode {
    /// Instrument the host. Play representative scenes, then close the game.
    Collect,
    /// Rebuild with the measurements from the last collection.
    Apply,
    /// Rebuild without profiling or profile feedback.
    Reset,
}

fn host_crate(args: &[OsString]) -> bool {
    args.windows(2).any(|pair| {
        pair[0] == "--crate-name"
            && matches!(
                pair[1].to_str(),
                Some("echora_gpu" | "echora_runtime" | "echora_run")
            )
    })
}

/// Invoked as RUSTC_WRAPPER by the local tuning build. Forward compiler
/// probes and all unrelated crates verbatim, including non-Unicode paths.
pub(super) fn compiler() -> Option<ExitCode> {
    let flag = std::env::var(FLAG).ok()?;
    if std::env::var_os("RUSTC_WRAPPER")? != std::env::current_exe().ok()?
        || !(flag.starts_with("-Cprofile-generate=") || flag.starts_with("-Cprofile-use="))
    {
        return None;
    }
    let mut args = std::env::args_os().skip(1);
    let compiler = args.next()?;
    let args = args.collect::<Vec<_>>();
    let mut cmd = Command::new(compiler);
    cmd.args(&args);
    if host_crate(&args) {
        cmd.arg(flag);
    }
    Some(match cmd.status() {
        Ok(status) if status.success() => ExitCode::SUCCESS,
        Ok(_) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("could not start rustc: {error}");
            ExitCode::FAILURE
        }
    })
}

fn profiler() -> Result<PathBuf> {
    let output = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
        .args(["--print", "target-libdir"])
        .output()
        .context("locate the compiler's LLVM tools")?;
    ensure!(
        output.status.success(),
        "rustc could not report its target library directory"
    );
    let dir = String::from_utf8(output.stdout)?;
    let tool = Path::new(dir.trim())
        .parent()
        .context("missing target library directory")?
        .join("bin/llvm-profdata")
        .with_extension(std::env::consts::EXE_EXTENSION);
    ensure!(
        tool.is_file(),
        "install llvm-profdata for this compiler with `rustup component add llvm-tools-preview`"
    );
    Ok(tool)
}

/// Only use the raw counters in this translation's own collection.
fn samples(folder: &Path) -> Result<Vec<PathBuf>> {
    ensure!(
        folder.symlink_metadata()?.is_dir(),
        "invalid profile directory"
    );
    let mut files = Vec::new();
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_file()
            && path.extension() == Some(OsStr::new("profraw"))
            && entry.file_name().to_string_lossy().starts_with("default_")
        {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn active(root: &Path) -> Result<Option<PathBuf>> {
    let token = match fs::read_to_string(root.join("collecting")) {
        Ok(token) => token,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let id = token.parse::<u128>().context("invalid profile session")?;
    Ok(Some(root.join(format!("raw-{id}"))))
}

fn discard(folder: &Path) -> Result<()> {
    if !folder.try_exists()? {
        return Ok(());
    }
    for file in samples(folder)? {
        fs::remove_file(file)?;
    }
    fs::remove_file(folder.join("build"))?;
    // Leave any files that do not belong to a compiler profile alone.
    let _ = fs::remove_dir(folder);
    Ok(())
}

fn profile_flag(kind: &str, path: &Path) -> Result<String> {
    let path = path
        .to_str()
        .context("a UTF-8 path is needed for profile data")?;
    Ok(format!("-Cprofile-{kind}={path}"))
}

fn compile(translation: &Path, flag: Option<&str>, jobs: usize) -> Result<()> {
    let mut command = Command::new(prepare::cargo());
    command
        .current_dir(translation)
        .args([
            "build",
            "--release",
            "--locked",
            "--offline",
            "-p",
            "echora-run",
            "-j",
        ])
        .arg(jobs.to_string())
        .env("CARGO_TARGET_DIR", translation.join("target"))
        .env_remove(FLAG);
    if let Some(flag) = flag {
        command
            .env("RUSTC_WRAPPER", std::env::current_exe()?)
            .env(FLAG, flag);
    }
    let status = command.status().context("start the host build")?;
    ensure!(status.success(), "host build failed ({status})");
    ensure!(
        prepare::runner_path(translation).is_file(),
        "host build produced no runner"
    );
    Ok(())
}

pub(super) fn build(translation: &Path, mode: Mode, jobs: usize) -> Result<()> {
    ensure!(jobs > 0, "at least one build job is needed");
    ensure!(
        prepare::is_ready(translation),
        "prepare this game with the current Echora build before tuning it"
    );
    let translation = std::path::absolute(translation)?;
    let root = translation.join("target/echora-tuning");
    fs::create_dir_all(&root)?;
    let lock = root.join("build.lock");
    fs::File::create_new(&lock).with_context(|| {
        format!(
            "cannot start another tuning build. Check {}",
            lock.display()
        )
    })?;
    struct Guard(PathBuf);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let _guard = Guard(lock);
    let previous = active(&root)?;
    let id = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    match mode {
        Mode::Collect => {
            profiler()?;
            let folder = root.join(format!("raw-{id}"));
            fs::create_dir(&folder)?;
            let flag = profile_flag("generate", &folder)?;
            fs::write(folder.join("build"), prepare::binary_identity())?;
            if let Err(error) = compile(&translation, Some(&flag), jobs) {
                let _ = discard(&folder);
                return Err(error);
            }
            fs::write(root.join("collecting"), id.to_string())?;
            println!("Play representative scenes and close the game before running tune apply.");
        }
        Mode::Apply => {
            let folder = previous.as_deref().context("run tune collect first")?;
            ensure!(
                fs::read_to_string(folder.join("build"))
                    .is_ok_and(|s| s == prepare::binary_identity()),
                "the host changed since collection. Run tune collect again"
            );
            let files = samples(folder)?;
            if files.is_empty() {
                bail!("no profile data yet. Play and close the game after tune collect");
            }
            let merged = root.join(format!("host-{id}.profdata"));
            let result = (|| {
                let status = Command::new(profiler()?)
                    .args(["merge", "--num-threads=2", "-o"])
                    .arg(&merged)
                    .args(files)
                    .status()
                    .context("merge the host profiles")?;
                ensure!(status.success(), "merging profiles failed ({status})");
                let flag = profile_flag("use", &merged)?;
                compile(&translation, Some(&flag), jobs)
            })();
            let _ = fs::remove_file(merged);
            result?;
            fs::remove_file(root.join("collecting"))?;
            println!("Installed the profile-guided runner.");
        }
        Mode::Reset => {
            compile(&translation, None, jobs)?;
            if previous.is_some() {
                fs::remove_file(root.join("collecting"))?;
            }
            println!("Restored the ordinary runner.");
        }
    }
    // Retain the source counters on any build failure. After success,
    // remove only the generated counters from the previous collection.
    if let Some(previous) = previous
        && let Err(error) = discard(&previous)
    {
        eprintln!(
            "Could not remove old counters in {} ({error})",
            previous.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_host_packages_are_instrumented() {
        for name in ["echora_runtime", "echora_gpu", "echora_run"] {
            assert!(host_crate(&[
                "--crate-name".into(),
                name.into(),
                "src/lib.rs".into()
            ]));
        }
        for name in [
            "echora_guest",
            "echora_translation",
            "gen_r_1",
            "build_script_build",
        ] {
            assert!(!host_crate(&[
                "--crate-name".into(),
                name.into(),
                "--extern".into(),
                "echora_gpu".into()
            ]));
        }
        assert!(!host_crate(&["-vV".into()]));
    }

    #[test]
    fn profiles_are_local_and_selection_is_non_recursive() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "echora-tune-test-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        fs::create_dir(&root)?;
        let marker = root.join("collecting");
        assert_eq!(active(&root)?, None);
        fs::write(&marker, "../outside")?;
        assert!(active(&root).is_err());
        fs::write(&marker, "74")?;
        let folder = active(&root)?.context("profile directory")?;
        assert_eq!(folder, root.join("raw-74"));
        fs::create_dir(&folder)?;
        fs::create_dir(folder.join("default_3.profraw"))?;
        fs::write(folder.join("default_1.profraw"), b"")?;
        fs::write(folder.join("other.profraw"), b"")?;
        fs::write(folder.join("default_2.txt"), b"")?;
        assert_eq!(samples(&folder)?, vec![folder.join("default_1.profraw")]);
        fs::write(folder.join("build"), b"test")?;
        discard(&folder)?;
        assert!(samples(&folder)?.is_empty());
        assert!(folder.join("other.profraw").is_file());
        assert!(folder.join("default_2.txt").is_file());
        assert!(folder.join("default_3.profraw").is_dir());
        fs::remove_dir_all(&root)?;
        Ok(())
    }
}
