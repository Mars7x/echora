//! Drive the real Skaera view with synthetic metadata, no game process,
//! controller thread, desktop settings or access to a player's files.

use super::*;
use skaera::{AssetSource, Modifiers, Role, TestAppContext, VisualTestContext};

fn open(
    cx: &mut TestAppContext,
    width: f32,
    has_game: bool,
) -> (Entity<Launcher>, &mut VisualTestContext) {
    cx.update(|cx| {
        Style::for_scheme("Inter".into(), false, widgets::style::DEFAULT_ACCENT).install(cx);
        cx.set_animations_enabled(false);
        bind_keys(cx);
    });
    let (launcher, window) = cx.add_window_view(|window, cx| {
        let mut launcher = Launcher::empty(View::new(cx), None, Settings::default(), cx);
        if has_game {
            launcher.game = Some(Game {
                title: "Series: Test game".into(),
                version: "Version 1".into(),
                path: "test.nup".into(),
                build: None,
                icon: None,
            });
        }
        window.focus(&launcher.default_focus(cx));
        launcher
    });
    window.simulate_resize(size(px(width), px(720.)));
    window.run_until_parked();
    (launcher, window)
}

fn click(window: &mut VisualTestContext, selector: &'static str) {
    let at = window
        .debug_bounds(selector)
        .unwrap_or_else(|| panic!("missing {selector}"))
        .center();
    window.simulate_click(at, Modifiers::default());
    window.run_until_parked();
}

fn press_pad(launcher: &Entity<Launcher>, window: &mut VisualTestContext, button: u64) {
    window.update(|window, cx| dispatch_pad(&launcher.downgrade(), None, button, window, cx));
    window.run_until_parked();
}

fn has(window: &mut VisualTestContext, role: Role, label: &str) -> bool {
    window
        .a11y_tree()
        .iter()
        .any(|node| node.role() == role && node.label() == Some(label))
}

fn focus(window: &mut VisualTestContext) -> Option<String> {
    window
        .a11y_focused()
        .and_then(|node| node.label().map(str::to_owned))
}

#[skaera::test]
fn keyboard_reaches_the_header_and_restores_focus(cx: &mut TestAppContext) {
    let (_, window) = open(cx, 840., false);
    assert!(has(window, Role::Button, "Open file…"));
    assert!(has(window, Role::Button, "Open folder…"));
    assert_eq!(focus(window).as_deref(), Some("Open file…"));
    window.simulate_keystrokes("right");
    assert_eq!(focus(window).as_deref(), Some("Open folder…"));
    window.simulate_keystrokes("tab");
    assert_eq!(focus(window).as_deref(), Some("Main menu"));
    window.simulate_keystrokes("shift-tab");
    assert_eq!(focus(window).as_deref(), Some("Open folder…"));
    window.simulate_keystrokes("left");
    assert_eq!(focus(window).as_deref(), Some("Open file…"));
    window.simulate_keystrokes("ctrl-,");
    assert!(has(window, Role::Dialog, "Settings"));
    window.simulate_keystrokes("escape");
    assert!(!has(window, Role::Dialog, "Settings"));
    assert_eq!(focus(window).as_deref(), Some("Open file…"));
}

#[skaera::test]
fn large_text_preserves_play(cx: &mut TestAppContext) {
    let (_, window) = open(cx, 760., true);
    let old = text::scale();
    text::set_scale(1.5);
    window.simulate_resize(size(px(750.), px(860.)));
    window.run_until_parked();
    let play = window.debug_bounds("play");
    let title = window.debug_bounds("title");
    text::set_scale(old);
    let play = play.expect("Play with large text");
    assert!(title.expect("game title with large text").bottom() <= play.top());
    assert_eq!(focus(window).as_deref(), Some("Play"));
}

#[skaera::test]
fn mouse_back_closes_settings(cx: &mut TestAppContext) {
    let (_, window) = open(cx, 840., true);
    window.simulate_keystrokes("ctrl-, ctrl-tab");
    let at = window
        .debug_bounds("resolution")
        .expect("resolution row")
        .center();
    let back = skaera::MouseButton::Navigate(skaera::NavigationDirection::Back);
    window.simulate_mouse_down(at, back, Modifiers::default());
    window.simulate_mouse_up(at, back, Modifiers::default());
    window.run_until_parked();
    assert!(!has(window, Role::Dialog, "Settings"));
    assert_eq!(focus(window).as_deref(), Some("Play"));
}

#[skaera::test]
fn game_and_play_are_centred_at_both_widths(cx: &mut TestAppContext) {
    let (_, window) = open(cx, 920., true);
    for width in [920., 360.] {
        window.simulate_resize(size(px(width), px(680.)));
        window.run_until_parked();
        assert_eq!(focus(window).as_deref(), Some("Play"));
        let play = window.debug_bounds("play").expect("play button");
        let title = window.debug_bounds("title").expect("game title");
        let game = window.debug_bounds("game-home").expect("selected game");
        assert!(title.bottom() <= play.top());
        for item in [game, title, play] {
            assert!((item.center().x - px(width / 2.)).abs() <= px(1.));
            assert!(item.left() >= px(0.) && item.right() <= px(width));
        }
        assert!(!has(window, Role::Group, "Last save"));
    }
    window.simulate_keystrokes("ctrl-,");
    for id in ["game", "display", "controls"] {
        let tab = window.debug_bounds(id).expect("tab");
        assert!(tab.left() >= px(0.) && tab.right() <= px(360.));
        assert!(tab.top() > px(340.));
    }
    click(window, "controls");
    assert!(has(window, Role::Switch, "Vibration"));
}

#[skaera::test]
fn choices_update_the_settings_file_and_dismiss(cx: &mut TestAppContext) {
    let dir = tempfile::tempdir().expect("settings directory");
    let path = dir.path().join("settings.toml");
    let (launcher, window) = open(cx, 920., true);
    window.update(|_, cx| launcher.update(cx, |app, _| app.settings_path = Some(path.clone())));
    window.simulate_keystrokes("ctrl-, ctrl-tab");
    assert!(has(window, Role::ComboBox, "Window mode"));
    click(window, "resolution");
    click(window, "choice-menu-value-3");
    let saved = Settings::load(&path).expect("settings saved");
    assert_eq!(
        saved.display.internal_resolution,
        InternalResolutionSetting::Height { height: 1440 }
    );
    assert!(window.debug_bounds("choice-menu").is_none());
    click(window, "controls");
    click(window, "vibration");
    assert_ne!(
        Settings::load(&path)
            .expect("updated settings")
            .input
            .vibration,
        saved.input.vibration
    );
    window.simulate_keystrokes("escape");
    assert_eq!(focus(window).as_deref(), Some("Play"));
}

#[skaera::test]
fn menu_and_shortcut_open_their_dialogs(cx: &mut TestAppContext) {
    let (_, window) = open(cx, 840., false);
    click(window, "main-menu");
    let rows = [
        "main-menu-menu-open-file",
        "main-menu-menu-open-folder",
        "main-menu-menu-source",
        "main-menu-menu-quit",
        "main-menu-menu-shortcuts",
        "main-menu-menu-about",
        "main-menu-menu-settings",
    ]
    .map(|item| {
        window
            .debug_bounds(item)
            .unwrap_or_else(|| panic!("missing {item}"))
    });
    assert!(
        rows.windows(2)
            .all(|pair| pair[0].bottom() <= pair[1].top())
    );
    click(window, "main-menu-menu-about");
    assert!(
        window
            .a11y_tree()
            .iter()
            .any(|node| node.role() == Role::Dialog)
    );
    window.simulate_keystrokes("escape ctrl-shift-/");
    assert!(has(window, Role::Dialog, "Keyboard shortcuts"));
    window.simulate_keystrokes("escape");
    assert!(!has(window, Role::Dialog, "Keyboard shortcuts"));
}

#[skaera::test]
fn controller_keys_change_pages_and_go_back(cx: &mut TestAppContext) {
    let (launcher, window) = open(cx, 840., true);
    press_pad(&launcher, window, button::PLUS);
    press_pad(&launcher, window, button::R);
    press_pad(&launcher, window, button::R);
    window.update(|_, cx| assert!(launcher.read(cx).settings_tab == SettingsTab::Controls));
    assert!(has(window, Role::Switch, "Vibration"));
    press_pad(&launcher, window, button::B);
    assert_eq!(focus(window).as_deref(), Some("Play"));
}

#[skaera::test]
fn controller_activates_the_focused_widget(cx: &mut TestAppContext) {
    let (launcher, window) = open(cx, 840., true);
    press_pad(&launcher, window, button::MINUS);
    assert_eq!(focus(window).as_deref(), Some("Main menu"));
    press_pad(&launcher, window, button::A);
    assert!(window.debug_bounds("main-menu-menu-settings").is_some());
    press_pad(&launcher, window, button::B);
    assert!(window.debug_bounds("main-menu-menu-settings").is_none());
    assert_eq!(focus(window).as_deref(), Some("Main menu"));
}

#[skaera::test]
fn settings_do_not_leave_a_choice_open_over_another_page(cx: &mut TestAppContext) {
    let (launcher, window) = open(cx, 840., true);
    window.simulate_keystrokes("ctrl-, ctrl-tab");
    click(window, "window-mode");
    assert!(window.debug_bounds("choice-menu-value-0").is_some());
    window.simulate_keystrokes("escape");
    assert!(window.debug_bounds("choice-menu-value-0").is_none());
    assert!(has(window, Role::Dialog, "Settings"));
    window.simulate_keystrokes("ctrl-shift-tab");
    window.update(|_, cx| {
        let app = launcher.read(cx);
        assert!(app.settings_tab == SettingsTab::Game);
        assert!(app.view.chooser.is_none());
    });
    window.simulate_keystrokes("alt-left");
    assert_eq!(focus(window).as_deref(), Some("Play"));
}

#[test]
fn all_launcher_icons_ship() {
    for name in [
        "input-gaming",
        "video-display",
        "open-menu",
        "input-keyboard",
        "external-link",
    ] {
        assert!(assets::Assets.load(name).unwrap().is_some(), "{name}");
    }
}

#[test]
fn controls_come_from_skaera() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let status = Command::new("sh")
        .arg(root.join("scripts/check-nothing-custom.sh"))
        .status()
        .expect("run style check");
    assert!(status.success());
}

#[skaera::test]
fn an_automatic_build_only_shows_progress(cx: &mut TestAppContext) {
    let (launcher, window) = open(cx, 840., true);
    window.update(|_, cx| {
        launcher.update(cx, |app, cx| {
            app.startup.automatic = true;
            app.preparing = Some(Arc::new(prepare::Preparation::default()));
            app.refocus = true;
            cx.notify();
        })
    });
    window.run_until_parked();
    assert!(window.debug_bounds("play").is_none());
    assert!(window.debug_bounds("main-menu").is_none());
    assert!(window.debug_bounds("title").is_some());
    window.simulate_keystrokes("ctrl-,");
    assert!(!has(window, Role::Dialog, "Settings"));
}
