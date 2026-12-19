//! Menu edits are local until the player accepts them. The setup window
//! and the game use the same settings file and the same display presets.

use std::path::PathBuf;

use echora_config::{
    ApplyClass, InternalResolutionSetting, SettingKey, Settings,
    choices::{CPU_CORES, RESOLUTIONS, VSYNC, WINDOW_MODES, selected},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Action {
    Up,
    Down,
    Left,
    Right,
    Defaults,
    Accept,
    Back,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Item {
    Volume,
    Vibration,
    Cores,
    Window,
    Resolution,
    Sync,
    DynamicResolution,
    Smoothing,
    Sharpening,
}

const ITEMS: &[Item] = &[
    Item::Volume,
    Item::Vibration,
    Item::Window,
    Item::Resolution,
    Item::Sync,
    Item::Cores,
    Item::DynamicResolution,
    Item::Smoothing,
    Item::Sharpening,
];

fn cycle<T: Copy + PartialEq>(value: &mut T, options: &[(&str, T)], step: isize) {
    let i = options.iter().position(|(_, v)| v == value);
    let next = match i {
        Some(i) => (i as isize + step).rem_euclid(options.len() as isize) as usize,
        None if step < 0 => options.len() - 1,
        None => 0,
    };
    *value = options[next].1;
}

impl Item {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Volume => "Master Volume",
            Self::Vibration => "Vibration",
            Self::Cores => "CPU Cores",
            Self::Window => "Window Mode",
            Self::Resolution => "Render Resolution",
            Self::Sync => "Vertical Sync",
            Self::DynamicResolution => "Dynamic Resolution",
            Self::Smoothing => "Anti-Aliasing",
            Self::Sharpening => "Sharpening",
        }
    }

    pub(super) fn detail(self) -> &'static str {
        match self {
            Self::Volume => "Adjust the volume of music, voices\nand sound effects.",
            Self::Vibration => "Allow the controller to vibrate\nduring play.",
            Self::Cores => "Auto uses up to six CPU cores.",
            Self::Window => "Choose how the game fills the screen.",
            Self::Resolution => {
                "Lower the resolution for faster play\nor raise it for a clearer picture."
            }
            Self::Sync => "Match the display’s refresh cycle\nto reduce screen tearing.",
            Self::DynamicResolution => "Let the game adjust resolution\nas the scene changes.",
            Self::Smoothing => "Smooth jagged edges with the\ngame’s SMAA filter.",
            Self::Sharpening => "Make fine details in the picture\nstand out.",
        }
    }

    pub(super) fn needs_restart(self) -> bool {
        let key = match self {
            Self::Volume => SettingKey::Volume,
            Self::Vibration => SettingKey::Vibration,
            Self::Cores => SettingKey::Workers,
            Self::Window => SettingKey::WindowMode,
            Self::Resolution => SettingKey::InternalResolution,
            Self::Sync => SettingKey::Vsync,
            Self::DynamicResolution => SettingKey::OcarinaOfTimeDynamicResolution,
            Self::Smoothing => SettingKey::OcarinaOfTimeSmaa,
            Self::Sharpening => SettingKey::OcarinaOfTimeSharpening,
        };
        key.apply_class() == ApplyClass::GameRestart
    }

    pub(super) fn value(self, settings: &Settings) -> String {
        let on_off = |value| if value { "On" } else { "Off" };
        let display = &settings.display;
        let game = &settings.addons.ocarina_of_time;
        match self {
            Self::Volume => format!("{}%", settings.audio.volume),
            Self::Vibration => on_off(settings.input.vibration).into(),
            Self::Cores => selected(&CPU_CORES, settings.cpu.workers)
                .unwrap_or("Auto")
                .into(),
            Self::Window => selected(&WINDOW_MODES, display.window_mode)
                .unwrap_or("Custom")
                .into(),
            Self::Resolution => match display.internal_resolution {
                InternalResolutionSetting::MatchOutput => "Window".into(),
                InternalResolutionSetting::Height { height } => format!("{height}p"),
                InternalResolutionSetting::Scale { percent } => format!("{percent}%"),
            },
            Self::Sync => selected(&VSYNC, display.vsync).unwrap_or("Custom").into(),
            Self::DynamicResolution => on_off(game.dynamic_resolution).into(),
            Self::Smoothing => if game.smaa { "SMAA" } else { "Off" }.into(),
            Self::Sharpening => on_off(game.sharpening).into(),
        }
    }

    pub(super) fn switch(self) -> bool {
        matches!(
            self,
            Self::Vibration | Self::DynamicResolution | Self::Smoothing | Self::Sharpening
        )
    }

    fn change(self, settings: &mut Settings, step: isize) {
        let display = &mut settings.display;
        let input = &mut settings.input;
        let game = &mut settings.addons.ocarina_of_time;
        match self {
            Self::Volume => {
                let volume = settings.audio.volume as isize;
                settings.audio.volume = (volume + 5 * step).clamp(0, 100) as u32;
            }
            Self::Vibration => input.vibration = !input.vibration,
            Self::Cores => cycle(&mut settings.cpu.workers, &CPU_CORES, step),
            Self::Window => cycle(&mut display.window_mode, &WINDOW_MODES, step),
            Self::Resolution => cycle(&mut display.internal_resolution, &RESOLUTIONS, step),
            Self::Sync => cycle(&mut display.vsync, &VSYNC, step),
            Self::DynamicResolution => game.dynamic_resolution = !game.dynamic_resolution,
            Self::Smoothing => game.smaa = !game.smaa,
            Self::Sharpening => game.sharpening = !game.sharpening,
        }
    }
}

pub(super) struct Menu {
    path: Option<PathBuf>,
    original: Settings,
    pub(super) settings: Settings,
    pub(super) row: usize,
    pub(super) error: Option<&'static str>,
    game_options: bool,
}

impl Menu {
    pub(super) fn open(path: Option<PathBuf>, game_options: bool) -> Self {
        let (original, error) = match path.as_deref().map(Settings::load) {
            Some(Ok(settings)) => (settings, None),
            Some(Err(error)) => {
                eprintln!("settings: {error}");
                (
                    Settings::default(),
                    Some("Couldn’t read settings. The file\nhas been left alone."),
                )
            }
            None => (
                Settings::default(),
                Some("No settings folder is available."),
            ),
        };
        Self {
            path,
            settings: original.clone(),
            original,
            row: 0,
            error,
            game_options,
        }
    }

    pub(super) fn items(&self) -> &'static [Item] {
        if self.game_options {
            ITEMS
        } else {
            &ITEMS[..6]
        }
    }

    /// Defaults affect only settings offered here. Keep device, binding
    /// and other game selections intact.
    fn reset(&mut self) {
        let defaults = Settings::default();
        let settings = &mut self.settings;
        settings.audio.volume = defaults.audio.volume;
        settings.input.vibration = defaults.input.vibration;
        settings.display.window_mode = defaults.display.window_mode;
        settings.display.internal_resolution = defaults.display.internal_resolution;
        settings.display.vsync = defaults.display.vsync;
        settings.cpu.workers = defaults.cpu.workers;
        if self.game_options {
            settings.addons.ocarina_of_time = defaults.addons.ocarina_of_time;
        }
    }

    pub(super) fn changed(&self) -> bool {
        self.settings != self.original
    }

    fn save(&mut self) -> bool {
        if !self.changed() {
            return true;
        }
        let Some(path) = &self.path else {
            return false;
        };
        // Changes in a second instance or an editor must not be lost.
        if !Settings::load(path).is_ok_and(|current| current == self.original) {
            self.error = Some("Settings changed elsewhere.\nReopen the menu to reload them.");
            return false;
        }
        match self.settings.save(path) {
            Ok(()) => true,
            Err(error) => {
                eprintln!("settings: {error}");
                self.error = Some("Couldn’t save settings. Check the\nfile and try again.");
                false
            }
        }
    }

    /// Return true to close. Cancelling drops the draft. A successful
    /// change is applied to the live session by the caller.
    pub(super) fn handle(&mut self, action: Action) -> bool {
        if action == Action::Back {
            self.settings = self.original.clone();
            return true;
        }
        if self.error.is_some() {
            return action == Action::Accept && self.save();
        }
        let items = self.items();
        match action {
            Action::Up => self.row = (self.row + items.len() - 1) % items.len(),
            Action::Down => self.row = (self.row + 1) % items.len(),
            Action::Left | Action::Right => {
                let step = if action == Action::Left { -1 } else { 1 };
                items[self.row].change(&mut self.settings, step);
            }
            Action::Defaults => self.reset(),
            Action::Accept => return self.save(),
            Action::Back => unreachable!(),
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::{Action::*, *};

    #[test]
    fn navigation_wraps_and_hides_unrelated_game_options() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        let mut menu = Menu::open(Some(path.clone()), false);
        menu.handle(Up);
        assert_eq!(menu.row, 5);
        menu.handle(Down);
        assert_eq!(menu.row, 0);
        assert_eq!(menu.items().last(), Some(&Item::Cores));
        assert!(menu.handle(Accept));
        assert!(!path.exists());
    }

    #[test]
    fn save_is_explicit_and_preserves_custom_values() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        let mut original = Settings::default();
        original.display.internal_resolution = InternalResolutionSetting::Scale { percent: 75 };
        original.save(&path).unwrap();
        let mut menu = Menu::open(Some(path.clone()), true);
        menu.handle(Left);
        assert!(menu.handle(Back));
        assert_eq!(Settings::load(&path).unwrap(), original);
        assert!(!menu.changed());
        menu.handle(Left);
        menu.handle(Down);
        menu.handle(Right);
        assert_eq!(menu.items().len(), 9);
        assert_eq!(Item::Resolution.value(&menu.settings), "75%");
        assert!(menu.handle(Accept));
        original.audio.volume -= 5;
        original.input.vibration = !original.input.vibration;
        assert_eq!(Settings::load(&path).unwrap(), original);
    }

    #[test]
    fn resetting_does_not_replace_hidden_settings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        let mut original = Settings::default();
        original.audio.volume = 15;
        original.audio.device = Some("Headphones".into());
        original.addons.ocarina_of_time.smaa = true;
        original.save(&path).unwrap();
        let mut menu = Menu::open(Some(path.clone()), false);
        assert!(!menu.handle(Defaults));
        assert!(menu.handle(Accept));
        original.audio.volume = Settings::default().audio.volume;
        assert_eq!(Settings::load(&path).unwrap(), original);
    }

    #[test]
    fn changing_rows_in_either_direction_keeps_values_valid() {
        for item in ITEMS {
            assert!(!item.label().is_empty() && !item.detail().is_empty());
            assert_eq!(
                item.needs_restart(),
                matches!(
                    item,
                    Item::Resolution | Item::DynamicResolution | Item::Cores
                )
            );
            let mut settings = Settings::default();
            for step in [-1, 1] {
                for _ in 0..25 {
                    item.change(&mut settings, step);
                    assert!(settings.validate().is_ok());
                    assert!(!item.value(&settings).is_empty());
                }
            }
        }
    }

    #[test]
    fn malformed_or_newer_settings_are_never_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.toml");
        let mut menu = Menu::open(Some(path.clone()), true);
        menu.handle(Left);
        std::fs::write(&path, "schema = 9000").unwrap();
        assert!(!menu.handle(Accept));
        assert!(menu.error.is_some());
        let mut next = Menu::open(Some(path.clone()), true);
        next.handle(Right);
        assert!(!next.changed());
        assert_eq!(std::fs::read_to_string(path).unwrap(), "schema = 9000");
    }
}
