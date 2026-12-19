//! Choose a game, adjust settings and play. The Linux launcher uses
//! Skaera on Wayland. Other platforms retain the original GPUI frontend.

#[cfg(not(target_os = "linux"))]
use gpui as toolkit;
#[cfg(target_os = "linux")]
use skaera as toolkit;

mod app;
mod install;
mod prepare;

fn main() -> std::process::ExitCode {
    #[cfg(target_os = "linux")]
    skaera::sandbox::dispatch();
    app::run()
}
