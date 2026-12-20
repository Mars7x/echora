//! Exercise the real prepare/lift process boundary without compiling a game.
#![allow(clippy::unwrap_used)]

use std::{fs, path::Path, process::Command};

fn write_module(path: &Path) {
    // One AArch64 RET and two small, uncompressed data sections.
    let mut module = vec![0; 0x100];
    module[..4].copy_from_slice(b"NSO0");
    for i in 0..3_u32 {
        let offset = 0x10 + i as usize * 16;
        for (dest, value) in module[offset..offset + 12]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip([0x100 + i * 4, i * 4096, 4])
        {
            dest.copy_from_slice(&value.to_le_bytes());
        }
        module.extend_from_slice(&0xd65f_03c0_u32.to_le_bytes());
    }
    fs::write(path, module).unwrap();
}

#[test]
fn prepare_reports_lift_progress_and_stops_on_failure() {
    let root = std::env::temp_dir().join(format!(
        "echora-prepare-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let exefs = root.join("-test program/exefs");
    fs::create_dir_all(&exefs).unwrap();
    for name in ["rtld", "main", "sdk"] {
        write_module(&exefs.join(name));
    }
    let prepare = || {
        let output = Command::new(env!("CARGO_BIN_EXE_echora"))
            .current_dir(&root)
            .args(["prepare", "--cache=-local cache", "--", "-test program"])
            .env("CARGO", root.join("missing-compiler"))
            .output()
            .unwrap();
        assert!(!output.status.success());
        (
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    };
    let (progress, error) = prepare();
    assert!(
        progress.contains("echora-prepare: lifted 1 of 1"),
        "{progress} {error}"
    );
    assert!(progress.contains("echora-prepare: step build"));
    assert!(error.contains("start cargo"), "{error}");
    for entry in fs::read_dir(root.join("-local cache/translations")).unwrap() {
        assert!(!entry.unwrap().path().join("prepared").exists());
    }
    let mut bad = vec![0; 0x100];
    bad[..4].copy_from_slice(b"NSO0");
    bad[0x10..0x14].copy_from_slice(&0x100_u32.to_le_bytes());
    bad[0x18..0x1c].copy_from_slice(&4_u32.to_le_bytes());
    fs::write(exefs.join("main"), bad).unwrap();
    let (progress, error) = prepare();
    assert!(progress.contains("echora-prepare: step lift"));
    assert!(!progress.contains("step build"));
    assert!(
        error.contains("text segment extends past the file"),
        "{error}"
    );
    fs::remove_dir_all(root).unwrap();
}
