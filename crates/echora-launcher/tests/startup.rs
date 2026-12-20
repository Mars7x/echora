//! Exercise the real entry point with a prepared game and no desktop.

#![cfg(target_os = "linux")]

use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Command};

#[test]
fn prepared_game_does_not_require_a_display_or_an_opt_in() {
    let binary = Path::new(env!("CARGO_BIN_EXE_echora-launcher"));
    let tmp = tempfile::tempdir_in(binary.parent().unwrap()).unwrap();
    let dir = tmp.path();
    let launcher = dir.join("echora-launcher");
    fs::hard_link(binary, &launcher).unwrap();
    let engine = dir.join("echora");
    fs::write(
        &engine,
        r#"#!/bin/sh
set -eu
test "$2" = "$HOME/test game.nup"
case "$1" in
    prepare) test "$3" = --check ;;
    run)
        test "$3" = --budget
        test "$4" = 18446744073709551615
        test "$ECHORA_WINDOW" = 1
        test "$ECHORA_AUDIO" = 1
        test "$ECHORA_RUN_REPORT" = on-error
        test "$ECHORA_SETTINGS" = "$HOME/settings.toml" ;;
    *) exit 2 ;;
esac
echo "$1" >> "$HOME/calls"
"#,
    )
    .unwrap();
    fs::set_permissions(&engine, fs::Permissions::from_mode(0o700)).unwrap();
    let game = dir.join("test game.nup");
    fs::write(&game, []).unwrap();
    fs::write(dir.join("last-game"), game.to_str().unwrap()).unwrap();
    let settings = dir.join("settings.toml");
    for legacy in [None, Some(false), Some(true)] {
        if let Some(skip) = legacy {
            fs::write(&settings, format!("[launcher]\nskip = {skip}\n")).unwrap();
        }
        let result = Command::new(&launcher)
            .env_clear()
            .env("HOME", dir)
            .env("ECHORA_SETTINGS", &settings)
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        let calls = dir.join("calls");
        assert_eq!(fs::read_to_string(&calls).unwrap(), "prepare\nrun\n");
        fs::remove_file(calls).unwrap();
    }
}
