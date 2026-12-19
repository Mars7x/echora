//! Presets shared by initial setup and the in-game menu.
//! Custom resolutions in the settings file remain valid.

use super::{InternalResolutionSetting, VsyncMode, WindowMode, Workers};

/// Internal resolution choices offered in settings.
pub const RESOLUTIONS: [(&str, InternalResolutionSetting); 5] = [
    ("Window", InternalResolutionSetting::MatchOutput),
    ("720p", InternalResolutionSetting::Height { height: 720 }),
    ("1080p", InternalResolutionSetting::Height { height: 1080 }),
    ("1440p", InternalResolutionSetting::Height { height: 1440 }),
    ("2160p", InternalResolutionSetting::Height { height: 2160 }),
];

/// How many CPU cores run the game: automatic (up to six), or a count.
pub const CPU_CORES: [(&str, Workers); 7] = [
    ("Auto", Workers::Auto),
    ("1", Workers::Count(1)),
    ("2", Workers::Count(2)),
    ("3", Workers::Count(3)),
    ("4", Workers::Count(4)),
    ("5", Workers::Count(5)),
    ("6", Workers::Count(6)),
];

pub const WINDOW_MODES: [(&str, WindowMode); 3] = [
    ("Windowed", WindowMode::Windowed),
    ("Borderless", WindowMode::BorderlessFullscreen),
    ("Fullscreen", WindowMode::ExclusiveFullscreen),
];

pub const VSYNC: [(&str, VsyncMode); 3] = [
    ("On", VsyncMode::On),
    ("Adaptive", VsyncMode::Adaptive),
    ("Off", VsyncMode::Off),
];

pub fn selected<T: PartialEq>(options: &[(&'static str, T)], value: T) -> Option<&'static str> {
    options
        .iter()
        .find(|(_, v)| v == &value)
        .map(|(name, _)| *name)
}
