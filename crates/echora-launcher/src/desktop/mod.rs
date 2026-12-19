//! The Skaera frontend. The main page has one action. The toolkit handles
//! window decorations, focus, menus, motion and modal keyboard navigation.

mod assets;
mod dialogs;
mod home;
mod preferences;

use super::*;
use echora_config::InternalResolutionSetting;
use skaera::{
    App, Application, Bounds, Entity, FocusHandle, KeyBinding, KeyDownEvent, Keystroke, Pixels,
    ScrollHandle, WeakEntity, WindowBackgroundAppearance, WindowBounds, WindowDecorations,
    WindowOptions, div,
    prelude::*,
    px, size,
    widgets::{
        self, HeaderBar, ScrollBar, ScrolledWindow, Style, Toast, ToastOverlay, Toasts,
        ToolbarView,
        focus::Ring,
        motion,
        navigation::breakpoints,
        style::{size as metrics, space, text},
        window,
    },
};

actions!(echora, [ShowShortcuts, ChooseFolder]);

pub(super) struct View {
    ring: Ring,
    scroll: ScrollHandle,
    bar: ScrollBar,
    settings_scroll: ScrollHandle,
    settings_bar: ScrollBar,
    dialog: motion::Presence<Sheet>,
    chooser: Option<(preferences::Choice, Bounds<Pixels>)>,
    toasts: Entity<Toasts>,
}

impl View {
    fn new(cx: &mut App) -> Self {
        let ring = Ring::default();
        ring.follow_focus(true);
        Self {
            ring,
            scroll: ScrollHandle::new(),
            bar: ScrollBar::default(),
            settings_scroll: ScrollHandle::new(),
            settings_bar: ScrollBar::default(),
            dialog: motion::Presence::new(),
            chooser: None,
            toasts: cx.new(|_| Toasts::new(Duration::from_secs(5))),
        }
    }
}

fn bind_keys(cx: &mut App) {
    let context = Some("Launcher");
    cx.bind_keys([
        KeyBinding::new("ctrl-o", ChooseGame, context),
        KeyBinding::new("ctrl-shift-o", ChooseFolder, context),
        KeyBinding::new("ctrl-,", ToggleSettings, context),
        KeyBinding::new("ctrl-?", ShowShortcuts, context),
        KeyBinding::new("ctrl-shift-/", ShowShortcuts, context),
        KeyBinding::new("ctrl-tab", NextTab, context),
        KeyBinding::new("ctrl-shift-tab", PrevTab, context),
        KeyBinding::new("ctrl-q", Quit, context),
    ]);
}

pub(super) fn run(startup: Startup) -> ExitCode {
    let desktop = widgets::Desktop::request();
    let status = std::rc::Rc::new(std::cell::Cell::new(ExitCode::SUCCESS));
    let window_status = status.clone();
    Application::new()
        .with_assets(assets::Assets)
        .run(move |cx| {
            widgets::init(cx, desktop.wait());
            bind_keys(cx);
            cx.on_window_closed(|cx| {
                if cx.windows().is_empty() {
                    cx.quit();
                }
            })
            .detach();
            let bounds = Bounds::centered(None, size(px(856.), px(540.)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                app_id: Some(APP_ID.into()),
                window_min_size: Some(size(px(360.), px(294.))),
                window_decorations: Some(WindowDecorations::Client),
                window_background: WindowBackgroundAppearance::Transparent,
                ..Default::default()
            };
            let opened = cx.open_window(options, |window, cx| {
                window.set_window_title("Echora");
                cx.new(|cx| {
                    cx.observe_window_appearance(window, |_, window, cx| {
                        Style::follow_window(window, cx);
                    })
                    .detach();
                    let launcher = Launcher::new(View::new(cx), startup, window, cx);
                    window.focus(&launcher.default_focus(cx));
                    launcher
                })
            });
            if let Err(error) = opened {
                eprintln!("echora-launcher: couldn't open a Wayland window: {error}");
                window_status.set(ExitCode::FAILURE);
                cx.quit();
                return;
            }
            cx.activate(true);
        });
    status.get()
}

// Give the focused widget the same events as the keyboard, including the
// release that activates a button. Menus and dialogs see each key first.
pub(super) fn dispatch_pad(
    _: &WeakEntity<Launcher>,
    movement: Option<Direction>,
    pressed: u64,
    window: &mut Window,
    cx: &mut App,
) {
    let arrow = movement.map(|direction| match direction {
        Direction::Left => "left",
        Direction::Right => "right",
        Direction::Up => "up",
        Direction::Down => "down",
    });
    let buttons = [
        (button::B, "escape"),
        (button::PLUS, "ctrl-,"),
        (button::MINUS, "tab"),
        (button::L | button::ZL, "ctrl-shift-tab"),
        (button::R | button::ZR, "ctrl-tab"),
        (button::A, "enter"),
    ];
    for key in arrow.into_iter().chain(
        buttons
            .into_iter()
            .filter_map(|(bits, key)| (pressed & bits != 0).then_some(key)),
    ) {
        window.set_focus_visible(true);
        let keystroke = Keystroke::parse(key).expect("controller binding");
        window.dispatch_keystroke(keystroke.clone(), cx);
        window.dispatch_event(
            skaera::PlatformInput::KeyUp(skaera::KeyUpEvent {
                keystroke,
                keycode: None,
            }),
            cx,
        );
    }
}

impl Launcher {
    pub(super) fn notify(&mut self, message: impl Into<SharedString>, cx: &mut Context<Self>) {
        self.view.toasts.update(cx, |toasts, cx| {
            toasts.push(Toast::new(message).failed(), cx)
        });
        cx.notify();
    }

    pub(super) fn reset_menu(&mut self) {
        self.view.chooser = None;
    }

    pub(super) fn default_focus(&self, cx: &App) -> FocusHandle {
        if self.busy() || self.sheet.is_some() {
            return self.focus.clone();
        }
        let id = if self.game.is_some() {
            "play"
        } else {
            "choose"
        };
        self.view.ring.handle(id.into(), cx)
    }

    fn key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let keys = &event.keystroke;
        let mods = keys.modifiers;
        if keys.key == "tab" && !(mods.control || mods.alt || mods.platform) {
            if mods.shift {
                window.focus_prev_section();
            } else {
                window.focus_next_section();
            }
            cx.stop_propagation();
        }
        if self.sheet.is_some() && (keys.key == "escape" || widgets::navigation::is_back_key(keys))
        {
            self.dismiss(window, cx);
            cx.stop_propagation();
        }
    }
}

impl Render for Launcher {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let style = cx.global::<Style>().clone();
        let floating = window::floating(window);
        window::set_inset(floating, window);
        let width = breakpoints::available_width(window);
        let animate = motion::animate(cx);
        self.view.ring.begin();
        if self.view.dialog.sync(self.sheet.as_ref(), animate) {
            motion::next_frame(window);
        }
        if std::mem::take(&mut self.refocus) && self.sheet.is_none() {
            window.focus(&self.default_focus(cx));
        }

        let header = HeaderBar::new("main-header")
            .px(px(space::M))
            .gap(px(space::S))
            .title(widgets::navigation::page_title("page-title", "Echora", &style).flex_1());
        let header = if self.progress_only() {
            header
        } else {
            header.end(self.main_menu(cx))
        };
        // A scrolling child has no percentage height to centre itself in.
        // Give it at least the viewport between the header and the bottom
        // edge, while letting a tall column scroll at its natural height.
        let inset = window.client_inset().unwrap_or_default();
        let height = window.viewport_size().height - inset * 2. - px(metrics::header_height(false));
        let page = ScrolledWindow::new("home", &self.view.scroll, &self.view.bar)
            .shadows(false, false)
            .child(self.home(width, &style, cx).min_h(height.max(px(0.))));
        let toolbar = ToolbarView::new("launcher")
            .top_bar(header)
            .scroll(&self.view.scroll)
            .content(page);
        let dialog = self.dialog(width, window, cx);
        let surface = div()
            .id("echora")
            .size_full()
            .relative()
            .bg(style.main)
            .text_color(style.text)
            .font_family(style.font.clone())
            .font_weight(skaera::FontWeight::MEDIUM)
            .text_size(text::BODY.px())
            .line_height(text::BODY.line_px())
            .key_context("Launcher")
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::key_down))
            .on_action(cx.listener(|_, _: &Quit, _, cx| cx.quit()))
            .on_action(cx.listener(|this, _: &ChooseGame, _, cx| this.choose_source(false, cx)))
            .on_action(cx.listener(|this, _: &ChooseFolder, _, cx| this.choose_source(true, cx)))
            .on_action(cx.listener(|this, _: &ToggleSettings, window, cx| {
                this.request_dialog(Sheet::Settings, window, cx)
            }))
            .on_action(cx.listener(|this, _: &ShowShortcuts, window, cx| {
                this.request_dialog(Sheet::Shortcuts, window, cx)
            }))
            .on_action(cx.listener(|this, _: &NextTab, _, cx| this.step_tab(1, cx)))
            .on_action(cx.listener(|this, _: &PrevTab, _, cx| this.step_tab(-1, cx)))
            .child(toolbar)
            .children(dialog)
            .children(self.choice_menu(cx))
            // Dialog scrims absorb pointer events before they can reach
            // the window. Listen above the scrim just for Back. Let the
            // focused dialog handle it as Escape so nested pages go first.
            .when(self.sheet.is_some(), |root| {
                root.child(div().absolute().inset_0().on_mouse_down(
                    skaera::MouseButton::Navigate(skaera::NavigationDirection::Back),
                    |_, window, cx| {
                        window.dispatch_keystroke(Keystroke::parse("escape").expect("Escape"), cx);
                        cx.stop_propagation();
                    },
                ))
            })
            .child(ToastOverlay::new(&self.view.toasts).focus_ring(&self.view.ring))
            .child(self.view.ring.overlay(window.focus_visible(), animate));
        window::frame(window::surface(surface, floating, &style), floating, &style)
    }
}

#[cfg(test)]
mod tests;
