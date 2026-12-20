//! Host GPU side of the NVN layer: native shader translation and Vulkan.

// Vulkan and the shader library are FFI: unsafe code is inherent here.
#![allow(
    unsafe_code,
    missing_debug_implementations,
    clippy::all,
    clippy::unwrap_used
)]
// Track changes to the compiler flags set by `echora tune` in Cargo's
// dependency information without invalidating guest translations.
const _: Option<&str> = option_env!("ECHORA_HOST_TUNE");

pub use ash;
pub mod compute;
pub mod condition;
pub mod draw;
mod fast_map;

pub use fast_map::FastMap;
pub mod loop_guard;
mod mesh_count;
mod occlusion;
pub use occlusion::SampleReport;
pub mod pool;
pub mod present;
pub mod renderer;
pub mod shader;
mod shader_cache;
mod timing;
pub mod video;
pub mod video_av1;
pub mod vulkan;
