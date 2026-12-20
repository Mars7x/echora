//! Installation, preparation and launch. Both frontends share the same
//! game, settings, controller and child process lifecycle.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use echora_config::{
    Settings,
    choices::{CPU_CORES, RESOLUTIONS, WINDOW_MODES},
};
use echora_content::ContentSource;
use echora_input::button;

use crate::toolkit::{
    Context, FocusHandle, Image, ImageFormat, PathPromptOptions, SharedString, Window, actions,
};
use crate::{install, prepare};

#[cfg_attr(target_os = "linux", path = "desktop/mod.rs")]
#[cfg_attr(not(target_os = "linux"), path = "legacy/mod.rs")]
mod view;

const APP_ID: &str = "io.github.mars7x.Echora";

actions!(
    echora,
    [
        Play,
        ToggleSettings,
        CloseSheet,
        ChooseGame,
        FocusNext,
        FocusPrev,
        FocusLeft,
        FocusUp,
        FocusRight,
        FocusDown,
        NextTab,
        PrevTab,
        Quit
    ]
);

/// The panel shown over the launcher.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sheet {
    Settings,
    About,
    #[cfg(target_os = "linux")]
    Shortcuts,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SettingsTab {
    Game,
    Display,
    Controls,
}

impl SettingsTab {
    const ALL: [Self; 3] = [Self::Game, Self::Display, Self::Controls];

    /// The tab `step` places after this one, wrapping around.
    fn step(self, step: isize) -> Self {
        let index = Self::ALL.iter().position(|&tab| tab == self).unwrap_or(0) as isize;
        Self::ALL[(index + step).rem_euclid(Self::ALL.len() as isize) as usize]
    }

    fn label(self) -> &'static str {
        match self {
            Self::Display => "Display",
            Self::Controls => "Controls",
            Self::Game => "Game",
        }
    }
}

/// The game the launcher will start.
struct Game {
    path: PathBuf,
    /// Title id and version of the program package.
    build: Option<(String, u32)>,
    title: SharedString,
    version: SharedString,
    icon: Option<Arc<Image>>,
}

struct Launcher {
    /// The launcher as a whole, holding focus when no control does, so its
    /// shortcuts keep working.
    focus: FocusHandle,
    /// Focus moves to the default control on the next frame, after the one
    /// that held it went away.
    refocus: bool,
    /// The control focused when a sheet opened, which gets focus back when
    /// it closes.
    return_focus: Option<FocusHandle>,
    game: Option<Game>,
    settings: Settings,
    settings_path: Option<PathBuf>,
    sheet: Option<Sheet>,
    #[cfg(not(target_os = "linux"))]
    sheet_focus: FocusHandle,
    /// The remembered game is still being read.
    loading: bool,
    settings_tab: SettingsTab,
    startup: Startup,
    /// The game being installed and how far the copy has got.
    installing: Option<Arc<install::Progress>>,
    /// The game being prepared to run (translated and built), before its
    /// first start.
    preparing: Option<Arc<prepare::Preparation>>,
    view: view::View,
}

/// The game process outlives the setup window. Keep its handle until the
/// event loop has released the desktop and controller resources.
#[derive(Default)]
struct Startup {
    automatic: bool,
    problem: Option<String>,
    child: Rc<RefCell<Option<Child>>>,
}

pub fn run() -> ExitCode {
    let show = std::env::args_os().skip(1).any(|arg| arg == "--show");
    let mut startup = Startup {
        automatic: !show,
        ..Startup::default()
    };
    // A prepared install never starts the GUI, even when an older settings
    // file still has launcher.skip = false.
    if !show
        && let Some(game) = last_game()
        && let Some(echora) = echora_binary()
        && prepare::is_prepared(prepare::command(&echora, &game, true))
    {
        let mut command = game_command(&echora, &game, echora_config::default_path().as_deref());
        let problem = match command.status() {
            Ok(status) => stop_message(status.code()).map(str::to_owned),
            Err(error) => Some(format!("Couldn't start the game: {error}")),
        };
        let Some(problem) = problem else {
            return ExitCode::SUCCESS;
        };
        // Leave a way to repair a broken install without trying it again.
        eprintln!("echora-launcher: {problem}");
        startup.problem = Some(problem);
        startup.automatic = false;
    }

    let child = startup.child.clone();
    let result = view::run(startup);
    let Some(mut child) = child.take() else {
        return result;
    };
    match child.wait() {
        Ok(status) => {
            if let Some(problem) = stop_message(status.code()) {
                eprintln!("echora-launcher: {problem}");
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(error) => {
            eprintln!("echora-launcher: couldn't wait for the game: {error}");
            ExitCode::FAILURE
        }
    }
}

/// The settings file's location and its contents, or defaults.
fn load_settings() -> (Option<PathBuf>, Settings) {
    let path = echora_config::default_path();
    let settings = path
        .as_deref()
        .map(Settings::load)
        .transpose()
        .unwrap_or_else(|error| {
            eprintln!("settings: {error}; using defaults");
            None
        })
        .unwrap_or_default();
    (path, settings)
}

/// The game chosen last time, if it is still there.
fn last_game() -> Option<PathBuf> {
    last_game_file()
        .and_then(|file| std::fs::read_to_string(file).ok())
        .map(|text| PathBuf::from(text.trim()))
        .filter(|path| path.exists())
        .or_else(|| installed_game(&install::data_dir()?.join("game")))
}

/// A fresh configuration can still find a single installed copy. When both
/// formats exist and no selection was saved, let the player choose.
fn installed_game(directory: &Path) -> Option<PathBuf> {
    let file = directory.join("game.nup");
    let dump = directory.join("dump");
    match (file.is_file(), dump.is_dir()) {
        (true, false) => Some(file),
        (false, true) => Some(dump),
        _ => None,
    }
}

/// The `echora` binary next to the launcher.
fn echora_binary() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .map(|exe| exe.with_file_name(format!("echora{}", std::env::consts::EXE_SUFFIX)))
        .filter(|path| path.is_file())
}

/// `echora run GAME` using the `echora` binary next to the launcher, with
/// no instruction budget: `run` stops test runs after a billion guest
/// instructions by default (a few seconds), but a player's game runs until
/// they close it.
fn game_command(echora: &Path, game: &Path, settings: Option<&Path>) -> Command {
    let mut command = Command::new(echora);
    command.args(run_arguments(game));
    game_environment(&mut command, settings, |name| {
        std::env::var_os(name).is_some()
    });
    command
}

/// `run GAME --budget MAX`: the largest budget never runs out.
fn run_arguments(game: &Path) -> [std::ffi::OsString; 4] {
    [
        "run".into(),
        game.into(),
        "--budget".into(),
        u64::MAX.to_string().into(),
    ]
}

/// The game's window and sound are on, as a player starting it expects,
/// unless the launcher's own environment already chooses (`is_set`); the
/// runtime leaves both off without them, for headless runs.
fn game_environment(command: &mut Command, settings: Option<&Path>, is_set: impl Fn(&str) -> bool) {
    if let Some(settings) = settings {
        command.env("ECHORA_SETTINGS", settings);
    }
    for name in ["ECHORA_WINDOW", "ECHORA_AUDIO"] {
        if !is_set(name) {
            command.env(name, "1");
        }
    }
    // A normal play session can produce a multi-megabyte JSON report.
    // Preserve diagnostics for failed runs and explicit measurements.
    if ![
        "ECHORA_RUN_REPORT",
        "ECHORA_STOP_PRESENT",
        "ECHORA_WALL_SECONDS",
        "ECHORA_PRESENT_INTERVALS",
        "ECHORA_TIMELINE",
        "ECHORA_PROFILE_FROM",
        "ECHORA_GPU_TIME",
        "ECHORA_CAPTURE_PRESENTS",
        "ECHORA_CAPTURE_EVERY",
    ]
    .into_iter()
    .any(is_set)
    {
        command.env("ECHORA_RUN_REPORT", "on-error");
    }
}

impl Launcher {
    fn busy(&self) -> bool {
        self.loading
            || self.installing.is_some()
            || self.preparing.is_some()
            || self.startup.child.borrow().is_some()
    }

    fn progress_only(&self) -> bool {
        self.startup.automatic && self.busy()
    }

    fn empty(
        view: view::View,
        settings_path: Option<PathBuf>,
        settings: Settings,
        cx: &Context<Self>,
    ) -> Self {
        Self {
            focus: cx.focus_handle(),
            view,
            refocus: false,
            return_focus: None,
            game: None,
            settings,
            settings_path,
            sheet: None,
            #[cfg(not(target_os = "linux"))]
            sheet_focus: cx.focus_handle(),
            loading: false,
            settings_tab: SettingsTab::Game,
            startup: Startup::default(),
            installing: None,
            preparing: None,
        }
    }

    fn new(
        view: view::View,
        startup: Startup,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let (settings_path, settings) = load_settings();
        let mut launcher = Self::empty(view, settings_path, settings, cx);
        launcher.startup = startup;
        if let Some(problem) = launcher.startup.problem.take() {
            launcher.notify(problem, cx);
        }
        // Read the remembered game off the UI thread so the window opens at
        // once; the title fills in when the game has been read.
        if let Some(last) = last_game() {
            launcher.loading = true;
            let task = cx
                .background_executor()
                .spawn(async move { read_game(&last) });
            cx.spawn_in(window, async move |this, cx| {
                let game = task.await;
                let _ = this.update_in(cx, |this, window, cx| {
                    this.loading = false;
                    match game {
                        Ok(game) => this.select_game(game, false, cx),
                        Err(message) => this.notify(message, cx),
                    }
                    if this.sheet.is_none() {
                        window.focus(&this.default_focus(cx));
                    }
                    cx.notify();
                });
            })
            .detach();
        }
        watch_controllers(window, cx);
        launcher
    }

    fn select_game(&mut self, game: Game, remember: bool, cx: &mut Context<Self>) {
        if remember && let Some(file) = last_game_file() {
            let _ = file
                .parent()
                .map(std::fs::create_dir_all)
                .transpose()
                .and_then(|_| std::fs::write(&file, game.path.display().to_string()));
        }
        self.game = Some(game);
        if self.startup.automatic && self.sheet.is_none() {
            self.play_selected(cx);
        }
        self.refocus = self.sheet.is_none();
        cx.notify();
    }

    #[cfg(not(target_os = "linux"))]
    fn choose_game(&mut self, _: &ChooseGame, _: &mut Window, cx: &mut Context<Self>) {
        self.choose_source(false, cx);
    }

    fn choose_source(&mut self, directory: bool, cx: &mut Context<Self>) {
        if self.busy() || self.sheet.is_some() {
            return;
        }
        // The Linux portal can select files or folders in one request.
        // Use distinct requests so a NUP remains selectable.
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: !directory,
            directories: directory,
            multiple: false,
            prompt: Some("Choose".into()),
        });
        cx.spawn(async move |this, cx| {
            let paths = match paths.await {
                Ok(Ok(Some(paths))) => paths,
                Ok(Err(error)) => {
                    let _ = this.update(cx, |this, cx| {
                        this.notify(format!("Couldn't open the file picker: {error}"), cx);
                    });
                    return;
                }
                _ => return,
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };
            let _ = this.update(cx, |this, cx| this.install_game(path, cx));
        })
        .detach();
    }

    /// Copies the chosen NUP or dump into Echora's data folder on another
    /// thread, then switches to the installed copy.
    fn install_game(&mut self, source: PathBuf, cx: &mut Context<Self>) {
        if self.busy() {
            return;
        }
        let Some(games) = install::data_dir().map(|dir| dir.join("game")) else {
            return self.notify("There's no data folder to install the game into", cx);
        };
        let progress = Arc::new(install::Progress::default());
        let worker = progress.clone();
        let task = cx.background_executor().spawn(async move {
            let mut game = read_game(&source).and_then(supported_build)?;
            game.path = install::install(&source, &games, &worker)
                .map_err(|error| format!("Couldn't install the game: {error}"))?;
            Ok::<_, String>(game)
        });
        self.installing = Some(progress.clone());
        // The sheet's controls go with it, so focus moves to the launcher.
        self.sheet = None;
        self.reset_menu();
        self.return_focus = None;
        self.refocus = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |this, cx| {
                this.installing = None;
                this.refocus = this.sheet.is_none();
                match result {
                    Ok(game) => this.select_game(game, true, cx),
                    Err(message) => this.notify(message, cx),
                }
                cx.notify();
            });
        })
        .detach();
        cx.spawn(async move |this, cx| {
            let mut last = None;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(150))
                    .await;
                let status = progress.status();
                let updated = this.update(cx, |this, cx| {
                    let current = this
                        .installing
                        .as_ref()
                        .is_some_and(|active| Arc::ptr_eq(active, &progress));
                    if current && last != Some(status) {
                        cx.notify();
                    }
                    current
                });
                if !matches!(updated, Ok(true)) {
                    break;
                }
                last = Some(status);
            }
        })
        .detach();
    }

    fn play(&mut self, _: &Play, _: &mut Window, cx: &mut Context<Self>) {
        self.play_selected(cx);
    }

    fn play_selected(&mut self, cx: &mut Context<Self>) {
        if self.busy() || self.sheet.is_some() || self.game.is_none() {
            return;
        }
        let Some(echora) = echora_binary() else {
            self.notify("The echora command wasn't found next to the launcher", cx);
            return;
        };
        self.prepare_game(&echora, cx);
    }

    /// Translates and builds the selected game with `echora prepare`,
    /// showing its progress, then starts it.
    fn prepare_game(&mut self, echora: &Path, cx: &mut Context<Self>) {
        let Some(game) = &self.game else {
            return;
        };
        let preparation = Arc::new(prepare::Preparation::default());
        if let Err(error) = preparation.start(prepare::command(echora, &game.path, false)) {
            self.notify(format!("Couldn't prepare the game: {error}"), cx);
            return;
        }
        self.preparing = Some(preparation.clone());
        // Play goes away while it builds, so focus moves to the launcher.
        self.reset_menu();
        self.refocus = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let mut last = None;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(250))
                    .await;
                let result = preparation.take_result();
                let status = preparation.step().status();
                let done = result.is_some();
                let updated = this.update(cx, |this, cx| {
                    if let Some(result) = result {
                        this.preparing = None;
                        this.refocus = this.sheet.is_none();
                        match result {
                            Ok(()) => this.start_game(cx),
                            Err(error) => {
                                this.notify(format!("Couldn't prepare the game: {error}"), cx);
                            }
                        }
                    }
                    if done || last != Some(status) {
                        cx.notify();
                    }
                });
                if done || updated.is_err() {
                    break;
                }
                last = Some(status);
            }
        })
        .detach();
    }

    fn start_game(&mut self, cx: &mut Context<Self>) {
        let Some(game) = &self.game else {
            return;
        };
        let Some(echora) = echora_binary() else {
            self.notify("The echora command wasn't found next to the launcher", cx);
            return;
        };
        let mut command = game_command(&echora, &game.path, self.settings_path.as_deref());
        let child = match command.spawn() {
            Ok(child) => child,
            Err(error) => {
                self.notify(format!("Couldn't start the game: {error}"), cx);
                return;
            }
        };
        self.startup.child.replace(Some(child));
        cx.quit();
    }

    fn change(&mut self, cx: &mut Context<Self>, edit: impl FnOnce(&mut Settings)) {
        edit(&mut self.settings);
        match &self.settings_path {
            Some(path) => {
                if let Err(error) = self.settings.save(path) {
                    self.notify(format!("Settings not saved: {error}"), cx);
                }
            }
            None => self.notify("No configuration folder, so settings aren't saved", cx),
        }
        cx.notify();
    }
}

/// What to tell the player about how the game ended (its exit `code`):
/// nothing after a clean exit.
fn stop_message(code: Option<i32>) -> Option<&'static str> {
    match code {
        Some(0) => None,
        Some(code) if code == i32::from(echora_config::UNSUPPORTED_DRIVER_EXIT) => {
            Some("This AMD graphics driver is too old for Echora. Update Mesa to 26.1.4 or newer.")
        }
        _ => Some("The game stopped. The run report has the details."),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Direction {
    Left,
    Up,
    Right,
    Down,
}

/// How often the controllers are read.
const PAD_POLL: Duration = Duration::from_millis(16);
/// A held direction repeats after this long, then every [`PAD_REPEAT`].
const PAD_REPEAT_DELAY: Duration = Duration::from_millis(400);
const PAD_REPEAT: Duration = Duration::from_millis(110);

/// The D-pad and the left stick, as directions.
const PAD_DIRECTIONS: [(u64, Direction); 8] = [
    (button::LEFT, Direction::Left),
    (button::UP, Direction::Up),
    (button::RIGHT, Direction::Right),
    (button::DOWN, Direction::Down),
    (button::STICK_L_LEFT, Direction::Left),
    (button::STICK_L_LEFT << 1, Direction::Up),
    (button::STICK_L_LEFT << 2, Direction::Right),
    (button::STICK_L_LEFT << 3, Direction::Down),
];

/// Drives the launcher from any connected controller, as the keyboard
/// does, with the Switch's layout the game uses: the D-pad or left stick
/// moves focus, A presses the focused control (as Enter), B goes back (as
/// Escape), + opens Settings, and L and R (or ZL and ZR) change settings
/// tab. Controllers are ignored while the game runs or another window is
/// active.
fn watch_controllers(window: &mut Window, cx: &mut Context<Launcher>) {
    let pads = echora_input::gamepads();
    cx.spawn_in(window, async move |this, cx| {
        let mut held = 0u64;
        // The direction being held, and when it next repeats.
        let mut repeat: Option<(Direction, Instant)> = None;
        loop {
            cx.background_executor().timer(PAD_POLL).await;
            let Ok(listening) = this.update_in(cx, |this, window, _| {
                !this.progress_only() && window.is_window_active()
            }) else {
                break;
            };
            // Ignore buttons held while another window had focus.
            let buttons = pads.state().buttons;
            let pressed = if listening { buttons & !held } else { 0 };
            held = buttons;
            if !listening {
                repeat = None;
                continue;
            }

            let now = Instant::now();
            let mut movement = None;
            if let Some(&(_, direction)) = PAD_DIRECTIONS.iter().find(|(bit, _)| pressed & bit != 0)
            {
                movement = Some(direction);
                repeat = Some((direction, now + PAD_REPEAT_DELAY));
            } else if let Some((direction, at)) = repeat {
                let still_held = PAD_DIRECTIONS
                    .iter()
                    .any(|&(bit, d)| d == direction && held & bit != 0);
                if !still_held {
                    repeat = None;
                } else if now >= at {
                    movement = Some(direction);
                    repeat = Some((direction, now + PAD_REPEAT));
                }
            }

            if movement.is_none() && pressed == 0 {
                continue;
            }
            // Dispatch like a key press, outside the view's update so the
            // focused widget can in turn call its handler on the view.
            let dispatched = cx.update(|window, cx| {
                view::dispatch_pad(&this, movement, pressed, window, cx);
            });
            if dispatched.is_err() {
                break;
            }
        }
    })
    .detach();
}

/// The one game build Echora translates: Ocarina of Time's update 1.1.1.
const SUPPORTED_TITLE: &str = "0400486024DEC000";
const SUPPORTED_VERSION: u32 = 131072;
const SUPPORTED_DISPLAY_VERSION: &str = "1.1.1";

/// `game`, if it is the build Echora supports; other games and versions are
/// refused before anything is installed.
fn supported_build(game: Game) -> Result<Game, String> {
    match &game.build {
        Some((title, version)) if title == SUPPORTED_TITLE && *version == SUPPORTED_VERSION => {
            Ok(game)
        }
        Some((title, _)) if title == SUPPORTED_TITLE => Err(format!(
            "This is {}. Echora needs version {SUPPORTED_DISPLAY_VERSION}.",
            game.version.to_lowercase()
        )),
        _ => Err(
            "Echora supports The Legend of Zelda: Ocarina of Time for Nintendo Switch 2 only"
                .into(),
        ),
    }
}

fn read_game(path: &Path) -> Result<Game, String> {
    let inventory = ContentSource::open(path)
        .and_then(|source| source.inventory())
        .map_err(|error| format!("That isn't a usable game: {error}"))?;
    let package = inventory
        .program_package
        .map(|index| &inventory.packages[index])
        .ok_or("That selection has no game program in it")?;
    let build = package
        .title_id
        .as_ref()
        .map(|title| (title.to_ascii_uppercase(), package.version));
    let known = build
        .as_ref()
        .is_some_and(|(title, version)| title == SUPPORTED_TITLE && *version == SUPPORTED_VERSION);
    let display = package
        .display_version
        .as_deref()
        .or_else(|| known.then_some(SUPPORTED_DISPLAY_VERSION));
    let version = match display {
        Some(display) => format!("Version {display}"),
        None => format!(
            "Version {}.{}.{}",
            package.version >> 16,
            (package.version >> 8) & 0xff,
            package.version & 0xff
        ),
    };
    let icon = package.icon.as_ref().map(|bytes| {
        let format = if bytes.starts_with(b"\x89PNG") {
            ImageFormat::Png
        } else {
            ImageFormat::Jpeg
        };
        Arc::new(Image::from_bytes(format, bytes.clone()))
    });
    Ok(Game {
        path: path.to_path_buf(),
        build,
        title: package
            .title_name
            .as_deref()
            .or_else(|| known.then_some("The Legend of Zelda: Ocarina of Time"))
            .unwrap_or("Unknown game")
            .to_owned()
            .into(),
        version: version.into(),
        icon,
    })
}

/// Splits a title into its series and the game's own name, for titles such
/// as "The Legend of Zelda Ocarina of Time" or "Series: Name".
fn split_title(title: &str) -> (Option<SharedString>, SharedString) {
    const SERIES: &str = "The Legend of Zelda";
    if let Some(rest) = title.strip_prefix(SERIES) {
        let rest = rest.trim_start_matches([':', ' ']);
        if !rest.is_empty() {
            return (Some(SERIES.into()), rest.to_owned().into());
        }
    }
    match title.split_once(": ") {
        Some((series, name)) => (Some(series.to_owned().into()), name.to_owned().into()),
        None => (None, title.to_owned().into()),
    }
}

fn last_game_file() -> Option<PathBuf> {
    echora_config::default_path().map(|settings| settings.with_file_name("last-game"))
}

#[cfg(test)]
mod tests {
    use super::{
        Game, game_environment, run_arguments, split_title, stop_message, supported_build,
    };

    #[test]
    fn finds_only_an_unambiguous_installation() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        assert_eq!(super::installed_game(dir), None);
        let dump = dir.join("dump");
        std::fs::create_dir(&dump).unwrap();
        assert_eq!(super::installed_game(dir), Some(dump.clone()));
        let file = dir.join("game.nup");
        std::fs::write(&file, []).unwrap();
        assert_eq!(super::installed_game(dir), None);
        std::fs::remove_dir(dump).unwrap();
        assert_eq!(super::installed_game(dir), Some(file));
    }

    #[test]
    fn a_refused_driver_gets_its_own_message() {
        assert_eq!(stop_message(Some(0)), None);
        let driver = stop_message(Some(i32::from(echora_config::UNSUPPORTED_DRIVER_EXIT)))
            .expect("a message");
        assert!(driver.contains("Mesa to 26.1.4"));
        let other = stop_message(Some(2)).expect("a message");
        assert!(other.contains("run report"));
        // Killed by a signal: no code.
        assert_eq!(stop_message(None), Some(other));
    }

    fn game(build: Option<(&str, u32)>, version: &str) -> Game {
        Game {
            path: "game.nup".into(),
            build: build.map(|(title, version)| (title.to_owned(), version)),
            title: "The Legend of Zelda: Ocarina of Time".into(),
            version: version.to_owned().into(),
            icon: None,
        }
    }

    #[test]
    fn only_the_supported_build_installs() {
        assert!(supported_build(game(Some(("0400486024DEC000", 131072)), "Version 1.1.1")).is_ok());
        let older = supported_build(game(Some(("0400486024DEC000", 65536)), "Version 1.0.0"));
        assert_eq!(
            older.err().unwrap(),
            "This is version 1.0.0. Echora needs version 1.1.1."
        );
        assert!(supported_build(game(Some(("0100000000010000", 0)), "Version 1.0")).is_err());
        assert!(supported_build(game(None, "Version 1.0")).is_err());
    }

    #[test]
    fn the_game_runs_without_a_budget() {
        let arguments = run_arguments(std::path::Path::new("game.nup"));
        assert_eq!(arguments[0], "run");
        assert_eq!(arguments[1], "game.nup");
        assert_eq!(arguments[2], "--budget");
        assert_eq!(arguments[3], u64::MAX.to_string().as_str());
    }

    /// The variables `command` sets for the game, by name.
    fn environment(command: &std::process::Command) -> Vec<(String, Option<String>)> {
        command
            .get_envs()
            .map(|(name, value)| {
                (
                    name.to_string_lossy().into_owned(),
                    value.map(|value| value.to_string_lossy().into_owned()),
                )
            })
            .collect()
    }

    #[test]
    fn the_game_starts_with_its_window_and_sound() {
        let mut command = std::process::Command::new("echora");
        game_environment(&mut command, Some(std::path::Path::new("s.toml")), |_| {
            false
        });
        let env = environment(&command);
        for (name, value) in [
            ("ECHORA_SETTINGS", "s.toml"),
            ("ECHORA_WINDOW", "1"),
            ("ECHORA_AUDIO", "1"),
            ("ECHORA_RUN_REPORT", "on-error"),
        ] {
            assert!(
                env.contains(&(name.into(), Some(value.into()))),
                "{name} in {env:?}"
            );
        }
    }

    #[test]
    fn measured_runs_and_explicit_report_settings_keep_their_reports() {
        for variable in [
            "ECHORA_RUN_REPORT",
            "ECHORA_STOP_PRESENT",
            "ECHORA_PRESENT_INTERVALS",
            "ECHORA_CAPTURE_EVERY",
            "ECHORA_GPU_TIME",
        ] {
            let mut command = std::process::Command::new("echora");
            game_environment(&mut command, None, |name| name == variable);
            assert!(
                !environment(&command)
                    .iter()
                    .any(|(name, _)| name == "ECHORA_RUN_REPORT"),
                "{variable}"
            );
        }
    }

    #[test]
    fn a_window_or_sound_choice_in_the_environment_is_kept() {
        let mut command = std::process::Command::new("echora");
        game_environment(&mut command, None, |name| name == "ECHORA_AUDIO");
        let env = environment(&command);
        assert!(env.contains(&("ECHORA_WINDOW".into(), Some("1".into()))));
        assert!(
            !env.iter()
                .any(|(name, _)| name == "ECHORA_AUDIO" || name == "ECHORA_SETTINGS")
        );
    }

    #[test]
    fn splits_series_from_the_title() {
        let (series, name) = split_title("The Legend of Zelda Ocarina of Time");
        assert_eq!(
            series.map(|s| s.to_string()).as_deref(),
            Some("The Legend of Zelda")
        );
        assert_eq!(name.to_string(), "Ocarina of Time");
        let (series, name) = split_title("The Legend of Zelda: Ocarina of Time");
        assert_eq!(
            series.map(|s| s.to_string()).as_deref(),
            Some("The Legend of Zelda")
        );
        assert_eq!(name.to_string(), "Ocarina of Time");
        let (series, name) = split_title("Some Game");
        assert_eq!(series, None);
        assert_eq!(name.to_string(), "Some Game");
    }
}
