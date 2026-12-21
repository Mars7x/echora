//! Start a prepared game directly or open setup using Skaera on Wayland.

mod app;
mod install;
mod prepare;

fn main() -> std::process::ExitCode {
    skaera::sandbox::dispatch();
    app::run()
}
