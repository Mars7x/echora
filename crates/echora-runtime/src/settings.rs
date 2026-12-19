//! The user's settings (`echora-config`) as the runtime applies them.
//!
//! The front end passes the settings file in `ECHORA_SETTINGS`; without it,
//! or when the file is invalid, the defaults apply (the reason is printed).
//! Debug environment switches (`ECHORA_WINDOW_SIZE`, `ECHORA_FULLSCREEN`,
//! `ECHORA_RESOLUTION`, `ECHORA_RESOLUTION_SCALE`) take precedence.
//!
//! Applied so far: window size and mode, internal render scale, vertical
//! sync, master volume, and vibration on or off.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use echora_config::{InternalResolutionSetting, Settings, WindowMode};

/// The settings, loaded on first use.
pub fn get() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    SETTINGS.get_or_init(|| {
        let Some(path) = std::env::var_os("ECHORA_SETTINGS") else {
            return Settings::default();
        };
        match Settings::load(std::path::Path::new(&path)) {
            Ok(settings) => settings,
            Err(error) => {
                eprintln!("settings: {error}; using defaults");
                Settings::default()
            }
        }
    })
}

/// Reference height for applications which have not initialized an NVN window.
const DEFAULT_GUEST_HEIGHT: u32 = 1080;

/// The render scale (numerator, denominator) the settings ask for, if any.
pub fn render_scale(guest_height: Option<u32>) -> Option<(u32, u32)> {
    let display = &get().display;
    let output_height = if display.internal_resolution == InternalResolutionSetting::MatchOutput {
        crate::window::shared()
            .and_then(|window| {
                window.handle()?;
                Some(window.size().1).filter(|&height| height != 0)
            })
            .or_else(|| {
                (crate::window::configured_mode() == WindowMode::Windowed)
                    .then(|| crate::window::initial_size().1)
            })
    } else {
        None
    };
    scale_for(
        display,
        guest_height.unwrap_or(DEFAULT_GUEST_HEIGHT),
        output_height,
    )
}

fn scale_for(
    display: &echora_config::DisplaySettings,
    guest_height: u32,
    output_height: Option<u32>,
) -> Option<(u32, u32)> {
    match display.internal_resolution {
        InternalResolutionSetting::MatchOutput => {
            output_height.map(|height| (height, guest_height))
        }
        InternalResolutionSetting::Height { height } => Some((height, guest_height)),
        InternalResolutionSetting::Scale { percent } => Some((percent, 100)),
    }
}

// Keep the audio thread independent of the presentation thread. Startup
// settings remain an immutable snapshot for the scheduler and guest setup.
struct Live {
    volume: AtomicU32,
    vibration: AtomicBool,
    wait_for_vsync: AtomicBool,
}

fn live() -> &'static Live {
    static VALUES: OnceLock<Live> = OnceLock::new();
    VALUES.get_or_init(|| Live {
        volume: AtomicU32::new(get().audio.volume),
        vibration: AtomicBool::new(get().input.vibration),
        wait_for_vsync: AtomicBool::new(get().display.vsync != echora_config::VsyncMode::Off),
    })
}

pub(crate) fn apply(settings: &Settings) {
    live()
        .volume
        .store(settings.audio.volume, Ordering::Relaxed);
    live()
        .vibration
        .store(settings.input.vibration, Ordering::Relaxed);
    live().wait_for_vsync.store(
        settings.display.vsync != echora_config::VsyncMode::Off,
        Ordering::Relaxed,
    );
    if !settings.input.vibration {
        // Release both motors even if the last guest request was nonzero.
        crate::input::stop_rumble();
    }
}

/// Whether the guest should wait for the display to release its textures.
pub(crate) fn wait_for_vsync() -> bool {
    live().wait_for_vsync.load(Ordering::Relaxed)
}

/// Master volume as a factor (0..=1).
pub fn master_volume() -> f32 {
    live().volume.load(Ordering::Relaxed).min(100) as f32 / 100.0
}

/// A vibration request, unless vibration is turned off.
pub fn rumble(device: u32, low: f32, high: f32) {
    if live().vibration.load(Ordering::Relaxed) {
        crate::input::rumble(device, low, high);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_scale_follows_the_internal_resolution_setting() {
        let mut display = echora_config::DisplaySettings::default();
        assert_eq!(scale_for(&display, 1080, Some(1440)), Some((1440, 1080)));
        assert_eq!(scale_for(&display, 1440, Some(1440)), Some((1440, 1440)));
        assert_eq!(scale_for(&display, 1440, None), None);
        assert_eq!(scale_for(&display, 1080, Some(2160)), Some((2160, 1080)));
        display.internal_resolution = InternalResolutionSetting::Height { height: 2160 };
        assert_eq!(scale_for(&display, 1080, Some(720)), Some((2160, 1080)));
        assert_eq!(scale_for(&display, 1440, Some(720)), Some((2160, 1440)));
        display.internal_resolution = InternalResolutionSetting::Scale { percent: 150 };
        assert_eq!(scale_for(&display, 1440, Some(720)), Some((150, 100)));
    }
}
