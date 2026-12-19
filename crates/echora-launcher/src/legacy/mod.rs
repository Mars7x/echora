//! The GPUI frontend for platforms without Skaera.

mod chrome;
mod nav;
mod ui;

use super::*;
use gpui::{
    Action, Animation, AnimationExt as _, AnyElement, App, Application, Bounds, BoxShadow, Context,
    CursorStyle, Decorations, Div, ElementId, FocusHandle, FontWeight, HitboxBehavior, Hsla,
    KeyBinding, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, ObjectFit, Pixels,
    ResizeEdge, SharedString, Stateful, TitlebarOptions, Window, WindowBackgroundAppearance,
    WindowBounds, WindowDecorations, WindowOptions, anchored, canvas, deferred, div, img, point,
    prelude::*, px, size,
};

use chrome::{ButtonLayout, WindowButton};
use nav::{Activate, Press as _, Stops};
use ui::{Kind, Size, color, palette, radius, space, text, u};

pub(super) struct View {
    /// The controls the keyboard and controllers reach.
    stops: Stops,
    /// The keyboard or a controller is being used to move focus, so focus
    /// rings show.
    keyboard: bool,
    /// The desktop allows animations.
    motion: bool,
    font: SharedString,
    /// The settings pop-up menu that is open, by id.
    open_menu: Option<&'static str>,
    /// A menu folding away after being closed, and which closing it is.
    closing_menu: Option<(&'static str, u64)>,
    menu_closes: u64,
    /// The menu closed by the current mouse press, so the release on its
    /// own button doesn't open it again.
    menu_dismissed: Option<&'static str>,
    /// The switch just flipped; only it animates.
    toggled: Option<&'static str>,
    /// Window buttons the desktop asks for, when decorations are ours.
    buttons: ButtonLayout,
    /// Corner radius of the window this frame (zero when maximized or tiled).
    corner: Pixels,
    /// Where a header press began, which turns into a window move once the
    /// pointer drags past [`DRAG_THRESHOLD`].
    press: Option<gpui::Point<Pixels>>,
    /// The desktop is moving the window. It may report the window inactive
    /// meanwhile, which mustn't dim the window buttons.
    dragging: bool,
    /// The resize edge under the pointer, if any.
    resize_edge: Option<ResizeEdge>,
    notice: Option<SharedString>,
    notice_generation: u64,
}

impl View {
    fn new(buttons: ButtonLayout, motion: bool, font: SharedString) -> Self {
        Self {
            stops: Stops::default(),
            keyboard: false,
            motion,
            font,
            open_menu: None,
            closing_menu: None,
            menu_closes: 0,
            menu_dismissed: None,
            toggled: None,
            buttons,
            corner: px(0.0),
            press: None,
            dragging: false,
            resize_edge: None,
            notice: None,
            notice_generation: 0,
        }
    }
}

pub(super) fn run() -> ExitCode {
    let buttons = ButtonLayout::from_desktop();
    let motion = ui::motion_enabled();
    Application::new()
        .with_assets(chrome::Icons)
        .run(move |cx: &mut App| {
            cx.bind_keys([
                KeyBinding::new("tab", FocusNext, Some("Launcher")),
                KeyBinding::new("shift-tab", FocusPrev, Some("Launcher")),
                KeyBinding::new("left", FocusLeft, Some("Launcher")),
                KeyBinding::new("up", FocusUp, Some("Launcher")),
                KeyBinding::new("right", FocusRight, Some("Launcher")),
                KeyBinding::new("down", FocusDown, Some("Launcher")),
                KeyBinding::new("ctrl-tab", NextTab, Some("Launcher")),
                KeyBinding::new("ctrl-shift-tab", PrevTab, Some("Launcher")),
                KeyBinding::new("ctrl-,", ToggleSettings, Some("Launcher")),
                KeyBinding::new("cmd-,", ToggleSettings, Some("Launcher")),
                KeyBinding::new("escape", CloseSheet, Some("Launcher")),
                KeyBinding::new("ctrl-o", ChooseGame, Some("Launcher")),
                KeyBinding::new("cmd-o", ChooseGame, Some("Launcher")),
                KeyBinding::new("ctrl-q", Quit, None),
                KeyBinding::new("cmd-q", Quit, None),
            ]);
            cx.on_action(|_: &Quit, cx| cx.quit());
            let bounds = Bounds::centered(None, size(px(960.0), px(600.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Echora".into()),
                    appears_transparent: false,
                    traffic_light_position: None,
                }),
                app_id: Some(APP_ID.into()),
                window_min_size: Some(size(px(720.0), px(460.0))),
                window_decorations: Some(WindowDecorations::Client),
                // Transparent so client-side decorations can round the corners
                // and draw the shadow.
                window_background: WindowBackgroundAppearance::Transparent,
                ..Default::default()
            };
            let font = ui::load_font(cx);
            let opened = cx.open_window(options, |window, cx| {
                cx.new(|cx| {
                    let launcher = Launcher::new(View::new(buttons, motion, font), window, cx);
                    cx.observe_window_activation(window, |this, window, cx| {
                        if window.is_window_active() {
                            this.view.dragging = false;
                        }
                        cx.notify();
                    })
                    .detach();

                    window.focus(&launcher.default_focus(cx));
                    launcher
                })
            });
            if let Err(error) = opened {
                eprintln!("echora-launcher: could not open a window: {error}");
                cx.quit();
            }
            cx.activate(true);
        });
    ExitCode::SUCCESS
}

impl Launcher {
    pub(super) fn reset_menu(&mut self) {
        self.view.open_menu = None;
    }

    /// The control focus rests on: Play, or Choose game on the empty
    /// screen, so Enter (or A) does the main thing at once. While a sheet is
    /// open, the sheet; otherwise the launcher itself.
    pub(super) fn default_focus(&self, cx: &App) -> FocusHandle {
        if self.sheet.is_some() {
            self.sheet_focus.clone()
        } else if self.installing.is_some() || self.preparing.is_some() || self.loading {
            self.focus.clone()
        } else if self.game.is_some() {
            self.view.stops.handle("play", cx)
        } else {
            self.view.stops.handle("choose", cx)
        }
    }

    /// Makes `el`, a button, a control the keyboard and controllers reach
    /// while `live`. Controls behind a sheet or an open menu aren't live.
    fn stop(&self, el: Stateful<Div>, live: bool, cx: &App) -> Stateful<Div> {
        self.stop_rounded(el, radius::CONTROL, live, cx)
    }

    /// [`Self::stop`] for a control rounded other than a button is, which
    /// the focus ring follows.
    fn stop_rounded(&self, el: Stateful<Div>, corner: f32, live: bool, cx: &App) -> Stateful<Div> {
        if !live {
            return el;
        }
        self.view.stops.add(el, corner, cx)
    }

    /// Shows a short message above the dock for a few seconds.
    pub(super) fn notify(&mut self, message: impl Into<SharedString>, cx: &mut Context<Self>) {
        self.view.notice = Some(message.into());
        self.view.notice_generation += 1;
        let generation = self.view.notice_generation;
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(Duration::from_secs(4)).await;
            let _ = this.update(cx, |this, cx| {
                if this.view.notice_generation == generation {
                    this.view.notice = None;
                    cx.notify();
                }
            });
        })
        .detach();
        cx.notify();
    }

    fn source_buttons(&self, size: Size, live: bool, cx: &mut Context<Self>) -> Div {
        div().flex().flex_wrap().gap(u(space::S)).children(
            [
                ("choose", "Choose NUP…", Kind::Primary, false),
                ("choose-folder", "Choose folder…", Kind::Secondary, true),
            ]
            .map(|(id, label, kind, directory)| {
                self.stop(ui::button(id, label, kind, size), live, cx)
                    .on_press(cx.listener(move |this, _, _, cx| {
                        this.choose_source(directory, cx);
                    }))
            }),
        )
    }

    fn toggle_settings(&mut self, _: &ToggleSettings, window: &mut Window, cx: &mut Context<Self>) {
        if self.sheet == Some(Sheet::Settings) {
            self.close_sheet(&CloseSheet, window, cx);
        } else {
            self.open_sheet(Sheet::Settings, window, cx);
        }
    }

    fn open_sheet(&mut self, sheet: Sheet, window: &mut Window, cx: &mut Context<Self>) {
        if self.sheet.is_none() {
            self.return_focus = window.focused(cx);
        }
        self.sheet = Some(sheet);
        self.view.open_menu = None;
        self.view.toggled = None;
        // Focus goes straight to the sheet's first control: the open
        // settings tab, or About's one button.
        let first = match sheet {
            Sheet::Settings => self.view.stops.handle(self.settings_tab.label(), cx),
            Sheet::About => self.view.stops.handle("source", cx),
        };
        window.focus(&first);
        cx.notify();
    }

    /// Closes the open menu, which folds away, and returns its id.
    fn close_menu(&mut self, cx: &mut Context<Self>) -> Option<&'static str> {
        let menu = self.view.open_menu.take()?;
        if self.view.motion {
            self.view.menu_closes += 1;
            let close = (menu, self.view.menu_closes);
            self.view.closing_menu = Some(close);
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(ui::MENU_OUT).await;
                let _ = this.update(cx, |this, cx| {
                    if this.view.closing_menu == Some(close) {
                        this.view.closing_menu = None;
                        cx.notify();
                    }
                });
            })
            .detach();
        }
        cx.notify();
        Some(menu)
    }

    /// Escape, B and the close buttons: closes an open menu first, then the
    /// sheet. Focus goes back to what opened it.
    fn close_sheet(&mut self, _: &CloseSheet, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(menu) = self.close_menu(cx) {
            window.focus(&self.view.stops.handle((menu, 0usize), cx));
            cx.notify();
            return;
        }
        if self.sheet.take().is_none() {
            return;
        }
        let target = self
            .return_focus
            .take()
            .unwrap_or_else(|| self.default_focus(cx));
        window.focus(&target);
        cx.notify();
    }

    fn focus_next(&mut self, _: &FocusNext, window: &mut Window, cx: &mut Context<Self>) {
        self.view.keyboard = true;
        window.focus_next();
        cx.notify();
    }

    fn focus_prev(&mut self, _: &FocusPrev, window: &mut Window, cx: &mut Context<Self>) {
        self.view.keyboard = true;
        window.focus_prev();
        cx.notify();
    }

    /// The arrow keys and a controller's D-pad and stick: focus moves to
    /// the nearest control that way.
    fn move_focus(&mut self, direction: Direction, window: &mut Window, cx: &mut Context<Self>) {
        self.view.keyboard = true;
        if let Some(target) = self
            .view
            .stops
            .toward(window.focused(cx).as_ref(), direction)
        {
            window.focus(&target);
        }
        cx.notify();
    }

    /// Ctrl+Tab and the shoulder buttons: the next or previous settings
    /// tab, while Settings is open.
    fn step_tab(&mut self, step: isize, window: &mut Window, cx: &mut Context<Self>) {
        if self.sheet != Some(Sheet::Settings) {
            return;
        }
        self.settings_tab = self.settings_tab.step(step);
        self.view.open_menu = None;
        self.view.toggled = None;
        // The focused control may have been on the old page.
        window.focus(&self.view.stops.handle(self.settings_tab.label(), cx));
        cx.notify();
    }
}

pub(super) fn dispatch_pad(
    launcher: &gpui::WeakEntity<Launcher>,
    direction: Option<Direction>,
    pressed: u64,
    window: &mut Window,
    cx: &mut App,
) {
    let mut actions: Vec<Box<dyn Action>> = direction
        .into_iter()
        .map(|direction| -> Box<dyn Action> {
            match direction {
                Direction::Left => Box::new(FocusLeft),
                Direction::Up => Box::new(FocusUp),
                Direction::Right => Box::new(FocusRight),
                Direction::Down => Box::new(FocusDown),
            }
        })
        .collect();
    if pressed & button::B != 0 {
        actions.push(Box::new(CloseSheet));
    }
    if pressed & button::PLUS != 0 {
        actions.push(Box::new(ToggleSettings));
    }
    if pressed & (button::L | button::ZL) != 0 {
        actions.push(Box::new(PrevTab));
    }
    if pressed & (button::R | button::ZR) != 0 {
        actions.push(Box::new(NextTab));
    }
    if pressed & button::A != 0 {
        actions.push(Box::new(Activate));
    }

    if !actions.is_empty() {
        let _ = launcher.update(cx, |this, cx| {
            this.view.keyboard = true;
            cx.notify();
        });
        for action in actions {
            window.dispatch_action(action, cx);
        }
    }
}

/// The people and projects Echora builds on, with what each contributed.
const CREDITS: [(&str, &str); 5] = [
    ("Andrew Slaiman (Mars7x)", "Creator of Echora"),
    ("Lichii and Mesa's NAK", "Shader instruction references"),
    ("GPUI by Zed Industries", "Launcher interface"),
    ("a55uka/nup", "NUP format specification"),
    ("Switchbrew, libnx, Atmosphère", "Format documentation"),
];

/// Space around the window for the shadow and the resize handles.
const WINDOW_INSET: f32 = 16.0;
/// Margin between a sheet and the window's edges.
const SHEET_MARGIN: f32 = 24.0;
const SHEET_OPEN: Duration = Duration::from_millis(150);

/// Dims the launcher behind a sheet; clicking outside the sheet closes it.
fn scrim(
    sheet: gpui::Stateful<gpui::Div>,
    corner: Pixels,
    animation_id: &'static str,
    motion: bool,
    cx: &mut Context<Launcher>,
) -> AnyElement {
    let sheet = sheet.on_click(|_, _, cx| cx.stop_propagation());
    let sheet = if motion {
        sheet
            .with_animation(animation_id, Animation::new(SHEET_OPEN), |sheet, t| {
                // Keep the panel legible as soon as its first frame arrives.
                sheet.opacity(0.9 + 0.1 * ui::ease_out(t))
            })
            .into_any_element()
    } else {
        sheet.into_any_element()
    };
    div()
        .id("scrim")
        .absolute()
        .inset_0()
        .rounded(corner)
        .flex()
        .items_center()
        .justify_center()
        .bg(color(palette::SCRIM))
        .on_click(cx.listener(|this, _, window, cx| this.close_sheet(&CloseSheet, window, cx)))
        .child(sheet)
        .into_any_element()
}

/// Window pixels as rems, so a sheet sized from the window scales with the
/// rest of its contents.
fn to_rems(pixels: Pixels, rem: Pixels) -> gpui::Rems {
    gpui::rems(f32::from(pixels) / f32::from(rem))
}

/// A sheet's surface: the window's own background, at a fixed size so
/// wrapped text is measured at its real width.
fn sheet(
    id: &'static str,
    width: Pixels,
    height: Option<Pixels>,
    surface: u32,
    rem: Pixels,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .w(to_rems(width, rem))
        .when_some(height, |el, height| el.h(to_rems(height, rem)))
        .flex()
        .rounded(u(radius::SHEET))
        .border_1()
        .border_color(color(palette::WINDOW_EDGE))
        .bg(color(surface))
}

impl Launcher {
    /// Room for a sheet inside the window.
    fn sheet_room(&self, window: &Window) -> (Pixels, Pixels) {
        let frame = window.client_inset().unwrap_or(px(0.0)) * 2.0 + px(SHEET_MARGIN * 2.0);
        let viewport = window.viewport_size();
        (viewport.width - frame, viewport.height - frame)
    }

    /// A sheet's close button. The mouse's way out: it takes no focus, as
    /// Escape and B close the sheet from anywhere in it.
    fn close_button(&self, cx: &mut Context<Self>) -> gpui::Stateful<gpui::Div> {
        ui::round_button("close-sheet", WindowButton::Close.icon(false), true)
            // Its click area reaches into the header's padding.
            .mr(px(-ui::ROUND_BUTTON_REACH))
            .on_click(cx.listener(|this, _, window, cx| this.close_sheet(&CloseSheet, window, cx)))
    }

    /// The window's plain background, rounded with the window.
    fn render_background(&self) -> impl IntoElement {
        div()
            .size_full()
            .rounded(self.view.corner)
            .bg(color(palette::BACKDROP))
    }

    fn render_title_bar(&self, window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        let client_side = matches!(window.window_decorations(), Decorations::Client { .. });
        let maximized = window.is_maximized();
        let active = window.is_window_active() || self.view.dragging;
        let buttons = |side: &[WindowButton]| {
            div()
                .flex()
                // The buttons' click areas fill the gap between them.
                .gap(px(space::M - 2.0 * ui::ROUND_BUTTON_REACH))
                .children(side.iter().map(|&button| {
                    ui::round_button(button.id(), button.icon(maximized), active)
                        // A press on a button must not start a window drag,
                        // nor a double-click maximize the window.
                        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                        .on_click(move |_, window, cx| {
                            cx.stop_propagation();
                            match button {
                                WindowButton::Minimize => window.minimize_window(),
                                WindowButton::Maximize => window.zoom_window(),
                                WindowButton::Close => window.remove_window(),
                            }
                        })
                }))
        };
        self.drag_window(
            div()
                .absolute()
                .top_0()
                .left_0()
                .right_0()
                .h(px(48.0))
                .px(px(space::M - ui::ROUND_BUTTON_REACH))
                .flex()
                .items_center()
                .justify_between()
                // The app's name, centred as a header bar's title is, where the
                // launcher draws its own header bar.
                .when(client_side, |el| {
                    el.child(
                        div()
                            .absolute()
                            .inset_0()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(u(text::HEADLINE))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(color(palette::LABEL))
                            .child("Echora"),
                    )
                })
                .child(div().when(client_side, |el| el.child(buttons(&self.view.buttons.left))))
                .child(div().when(client_side, |el| {
                    el.child(buttons(&self.view.buttons.right))
                })),
            cx,
        )
    }

    fn render_setup(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (title, content) = if let Some(installation) = &self.installing {
            let (stage, percent) = installation.status();
            (
                "Installing game",
                ui::progress_details(stage, percent).into_any_element(),
            )
        } else {
            let content = div()
                .flex()
                .flex_col()
                .items_start()
                .gap(u(space::XL))
                .child(
                    div()
                        .text_size(u(text::BODY))
                        .text_color(color(palette::SECONDARY_LABEL))
                        .child("Use a game package or an extracted dump."),
                )
                .child(self.source_buttons(Size::Large, self.sheet.is_none(), cx));
            ("Add a game", content.into_any_element())
        };
        div()
            .absolute()
            .inset_0()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .pb(u(72.0))
            .child(
                div()
                    .w(u(400.0))
                    .p(u(space::XL))
                    .rounded(u(radius::SHEET))
                    .border_1()
                    .border_color(color(palette::BORDER))
                    .bg(color(palette::SURFACE))
                    .flex()
                    .flex_col()
                    .gap(u(space::L))
                    .child(
                        div()
                            .text_size(u(text::LARGE_TITLE))
                            .font_weight(FontWeight::BOLD)
                            .text_color(color(palette::LABEL))
                            .child(title),
                    )
                    .child(content),
            )
    }

    /// Settings and About; the whole bottom bar on the empty screen, and
    /// beside Play on the game screen.
    fn secondary_actions(&self, cx: &mut Context<Self>) -> [gpui::Stateful<gpui::Div>; 2] {
        let active = self.sheet.is_none();
        let settings = self
            .stop(
                ui::button("settings", "Settings", Kind::Secondary, Size::Large).w(u(DOCK_BUTTON)),
                active,
                cx,
            )
            .when(active, |button| {
                button.on_press_down(cx.listener(|this, _, window, cx| {
                    window.focus(&this.view.stops.handle("settings", cx));
                    this.toggle_settings(&ToggleSettings, window, cx)
                }))
            });
        let about = self
            .stop(
                ui::button("about", "About", Kind::Secondary, Size::Large).w(u(DOCK_BUTTON)),
                active,
                cx,
            )
            .when(active, |button| {
                button.on_press_down(cx.listener(|this, _, window, cx| {
                    window.focus(&this.view.stops.handle("about", cx));
                    this.open_sheet(Sheet::About, window, cx)
                }))
            });
        [settings, about]
    }

    /// Settings and About stay out of the main action.
    fn render_dock(&self, cx: &mut Context<Self>) -> AnyElement {
        div()
            .flex()
            .items_center()
            .gap(u(space::S))
            .p(u(space::S))
            .rounded(u(radius::DOCK))
            .border_1()
            .border_color(color(palette::BORDER))
            .bg(color(palette::MATERIAL))
            .children(self.secondary_actions(cx))
            .into_any_element()
    }

    /// Centred title and Play, with preparation progress on first launch.
    fn render_hero(&self, cx: &mut Context<Self>) -> AnyElement {
        let Some(game) = &self.game else {
            return div().into_any_element();
        };
        let (series, name) = split_title(&game.title);
        let actions = if let Some(preparation) = &self.preparing {
            let (stage, percent) = preparation.step().status();
            ui::progress_panel(stage, percent).into_any_element()
        } else {
            let active = self.sheet.is_none();
            let play = self
                .stop(
                    ui::button(
                        "play",
                        if self.running { "Running" } else { "Play" },
                        Kind::Primary,
                        Size::Large,
                    )
                    .w(u(DOCK_BUTTON)),
                    active,
                    cx,
                )
                .when(self.running, |el| el.opacity(0.6))
                .on_press(cx.listener(|this, _, window, cx| this.play(&Play, window, cx)));
            div().flex().gap(u(space::S)).child(play).into_any_element()
        };
        div()
            .flex()
            .flex_col()
            .items_center()
            .text_center()
            .when_some(series, |el, series| {
                el.child(
                    div()
                        .font_family(ui::TITLE_FONT)
                        .text_size(u(text::HEADLINE))
                        .text_color(color(palette::SECONDARY_LABEL))
                        .child(series),
                )
            })
            .child(
                div()
                    .font_family(ui::TITLE_FONT)
                    .text_size(u(text::HERO))
                    .line_height(gpui::relative(1.1))
                    .font_weight(FontWeight::BOLD)
                    .text_color(color(palette::LABEL))
                    .child(name),
            )
            .child(div().pt(u(space::XL)).child(actions))
            .into_any_element()
    }

    /// Makes `el` behave as a header bar does: dragging it moves the
    /// window, a double-click maximizes or restores it, and a right-click
    /// opens the window menu.
    fn drag_window(&self, el: gpui::Div, cx: &mut Context<Self>) -> gpui::Div {
        el.on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, event: &MouseDownEvent, window, _| {
                if event.click_count == 2 {
                    window.zoom_window();
                } else {
                    this.view.press = Some(event.position);
                }
            }),
        )
        .on_mouse_down(MouseButton::Right, |event, window, _| {
            window.show_window_menu(event.position);
        })
        .on_mouse_up(
            MouseButton::Left,
            cx.listener(|this, _, _, _| this.view.press = None),
        )
        .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, window, _| {
            let Some(press) = this.view.press else {
                return;
            };
            if !event.dragging() {
                this.view.press = None;
            } else if (event.position - press).magnitude() >= f64::from(DRAG_THRESHOLD) {
                this.view.press = None;
                this.view.dragging = true;
                window.start_window_move();
            }
        }))
    }

    fn render_settings(&self, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let (room_w, room_h) = self.sheet_room(window);
        let scale = window.rem_size() / px(16.0);
        let width = room_w.min(px(760.0) * scale);
        let height = room_h.min(px(460.0) * scale);
        // An open menu keeps focus to itself.
        let live = self.view.open_menu.is_none();
        let title = self.drag_window(
            div()
                .flex_none()
                .h(u(48.0))
                .px(u(space::L + space::XS))
                .flex()
                .items_center()
                .text_size(u(text::HEADLINE))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(color(palette::LABEL))
                .child("Settings"),
            cx,
        );
        // The sidebar's own colour, rounded on the sheet's left corners:
        // children are not clipped to the sheet's rounding.
        let tabs = div()
            .flex_none()
            .w(u(180.0))
            .flex()
            .flex_col()
            .rounded_l(u(radius::SHEET))
            .bg(color(palette::SIDEBAR))
            .child(title)
            .child(
                div()
                    .px(u(space::S))
                    .flex()
                    .flex_col()
                    .gap(u(2.0))
                    .children(SettingsTab::ALL.into_iter().map(|tab| {
                        let selected = tab == self.settings_tab;
                        self.stop(
                            div()
                                .id(tab.label())
                                .h(u(36.0))
                                .px(u(space::M))
                                .flex()
                                .items_center()
                                .rounded(u(radius::CONTROL))
                                .text_size(u(text::BODY))
                                .when(selected, |el| {
                                    el.bg(color(palette::SELECTED))
                                        .text_color(color(palette::LABEL))
                                })
                                .when(!selected, |el| {
                                    el.text_color(color(palette::SECONDARY_LABEL))
                                        .hover(|style| {
                                            style
                                                .bg(color(palette::FILL))
                                                .text_color(color(palette::LABEL))
                                        })
                                })
                                .child(tab.label()),
                            live,
                            cx,
                        )
                        .on_press(cx.listener(move |this, _, _, cx| {
                            this.settings_tab = tab;
                            this.view.open_menu = None;
                            this.view.toggled = None;
                            cx.notify();
                        }))
                    })),
            );
        let header = self
            .drag_window(
                div()
                    .flex_none()
                    .h(u(48.0))
                    .pl(u(space::XL))
                    .pr(u(space::M))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(u(text::HEADLINE))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(color(palette::LABEL))
                            .child(self.settings_tab.label()),
                    ),
                cx,
            )
            .child(self.close_button(cx));
        let page = div()
            .flex()
            .flex_col()
            .gap(u(space::XL))
            .children(self.settings_page(window, true, cx));
        let content = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .child(header)
            .child(
                div()
                    .id("settings-page")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .px(u(space::XL))
                    .pt(u(space::XS))
                    .pb(u(space::XL))
                    .child(page),
            );
        let surface = palette::VIEW;
        let sheet = sheet("settings", width, Some(height), surface, window.rem_size())
            .track_focus(&self.sheet_focus)
            .child(tabs)
            .child(content);
        scrim(
            sheet,
            self.view.corner,
            "settings-open",
            self.view.motion,
            cx,
        )
    }

    fn settings_page(
        &self,
        window: &Window,
        live: bool,
        cx: &mut Context<Self>,
    ) -> Vec<AnyElement> {
        let settings = &self.settings;
        let motion = self.view.motion;
        let toggled = self.view.toggled;
        // A setting that is on or off: the whole row flips it.
        let switch = |id: &'static str,
                      titles: gpui::Div,
                      on: bool,
                      flip: fn(&mut Settings),
                      cx: &mut Context<Self>| {
            self.stop_rounded(
                ui::switch_row(id, titles, on, motion && toggled == Some(id)),
                radius::CARD,
                live,
                cx,
            )
            .on_press(cx.listener(move |this, _, _, cx| {
                this.view.toggled = Some(id);
                this.change(cx, flip);
            }))
            .into_any_element()
        };
        match self.settings_tab {
            SettingsTab::Game => {
                let mut page = self.game_page(live, cx);
                if self.game.is_some() {
                    page.push(
                        ui::group(
                            Some("Add-ons"),
                            vec![
                                switch(
                                    "ocarina-dynamic-resolution",
                                    ui::titles(
                                        "Dynamic resolution",
                                        Some(
                                            "Let Ocarina of Time change its 3D resolution.".into(),
                                        ),
                                    ),
                                    settings.addons.ocarina_of_time.dynamic_resolution,
                                    |settings| {
                                        let options = &mut settings.addons.ocarina_of_time;
                                        options.dynamic_resolution = !options.dynamic_resolution;
                                    },
                                    cx,
                                ),
                                switch(
                                    "ocarina-smaa",
                                    ui::titles(
                                        "SMAA",
                                        Some(
                                            "Smooth edges using Ocarina of Time's SMAA pass."
                                                .into(),
                                        ),
                                    ),
                                    settings.addons.ocarina_of_time.smaa,
                                    |settings| {
                                        let options = &mut settings.addons.ocarina_of_time;
                                        options.smaa = !options.smaa;
                                    },
                                    cx,
                                ),
                                switch(
                                    "ocarina-sharpening",
                                    ui::titles(
                                        "Sharpening",
                                        Some(
                                            "Sharpen the image during Ocarina of Time's resolve."
                                                .into(),
                                        ),
                                    ),
                                    settings.addons.ocarina_of_time.sharpening,
                                    |settings| {
                                        let options = &mut settings.addons.ocarina_of_time;
                                        options.sharpening = !options.sharpening;
                                    },
                                    cx,
                                ),
                            ],
                        )
                        .into_any_element(),
                    );
                }
                page
            }
            SettingsTab::Display => vec![
                ui::group(
                    None,
                    vec![
                        ui::row(
                            None,
                            ui::titles("Window mode", None),
                            Some(self.popup(
                                "mode",
                                &WINDOW_MODES,
                                settings.display.window_mode,
                                window,
                                live,
                                cx,
                                |s, v| s.display.window_mode = v,
                            )),
                        )
                        .into_any_element(),
                        ui::row(
                            None,
                            ui::titles("Internal resolution", None),
                            Some(self.popup(
                                "resolution",
                                &RESOLUTIONS,
                                settings.display.internal_resolution,
                                window,
                                live,
                                cx,
                                |s, v| s.display.internal_resolution = v,
                            )),
                        )
                        .into_any_element(),
                        ui::row(
                            None,
                            ui::titles(
                                "CPU cores",
                                Some(
                                    "Auto uses up to six, as many as the console gives the game."
                                        .into(),
                                ),
                            ),
                            Some(self.popup(
                                "cores",
                                &CPU_CORES,
                                settings.cpu.workers,
                                window,
                                live,
                                cx,
                                |s, v| s.cpu.workers = v,
                            )),
                        )
                        .into_any_element(),
                    ],
                )
                .into_any_element(),
            ],
            SettingsTab::Controls => vec![
                ui::group(
                    None,
                    vec![switch(
                        "vibration",
                        ui::titles("Vibration", None),
                        settings.input.vibration,
                        |s| s.input.vibration = !s.input.vibration,
                        cx,
                    )],
                )
                .into_any_element(),
            ],
            SettingsTab::Launcher => vec![
                ui::group(
                    None,
                    vec![switch(
                        "skip",
                        ui::titles(
                            "Skip launcher",
                            Some(
                                "Start the game directly. Choose Open launcher from \
                                     Echora's app menu to come back."
                                    .into(),
                            ),
                        ),
                        settings.launcher.skip,
                        |s| s.launcher.skip = !s.launcher.skip,
                        cx,
                    )],
                )
                .into_any_element(),
            ],
        }
    }

    /// A pop-up button over `choices` that opens a menu of them; picking
    /// one saves it.
    #[allow(clippy::too_many_arguments)]
    fn popup<T: Copy + PartialEq + 'static>(
        &self,
        id: &'static str,
        choices: &'static [(&'static str, T)],
        current: T,
        window: &Window,
        live: bool,
        cx: &mut Context<Self>,
        apply: fn(&mut Settings, T),
    ) -> AnyElement {
        let open = live && self.view.open_menu == Some(id);
        let selected = choices
            .iter()
            .position(|(_, value)| *value == current)
            .unwrap_or(0);
        let label = choices[selected].0;
        let button = self
            .stop(
                ui::popup_button((id, 0usize), label),
                live && self.view.open_menu.is_none(),
                cx,
            )
            .on_press(cx.listener(move |this, _, window, cx| {
                if this.view.menu_dismissed.take() == Some(id) {
                    return;
                }
                if this.view.open_menu == Some(id) {
                    this.close_menu(cx);
                    window.focus(&this.view.stops.handle((id, 0usize), cx));
                } else {
                    // Focus starts on the current choice.
                    this.view.open_menu = Some(id);
                    window.focus(&this.view.stops.handle((id, selected + 1), cx));
                }
                cx.notify();
            }));
        // Where the menu hangs, below the button's right edge, above
        // everything else.
        let hang = |menu: AnyElement| {
            div().absolute().top(u(36.0)).right_0().child(
                deferred(
                    anchored()
                        .anchor(gpui::Corner::TopRight)
                        .snap_to_window_with_margin(px(space::S))
                        .child(menu),
                )
                .with_priority(2),
            )
        };
        if !open {
            // A menu just closed folds away, no longer taking input.
            let closing = self
                .view
                .closing_menu
                .filter(|&(menu, _)| live && menu == id)
                .map(|(_, close)| {
                    let menu =
                        ui::menu(choices.iter().enumerate().map(|(index, &(label, value))| {
                            ui::menu_item((id, index + 1), label, value == current)
                        }));
                    hang(ui::menu_closing(
                        menu,
                        choices.len(),
                        ElementId::Name(format!("{id}-close-{close}").into()),
                    ))
                });
            return div()
                .relative()
                .flex_none()
                .child(button)
                .children(closing)
                .into_any_element();
        }
        let menu = ui::menu(choices.iter().enumerate().map(|(index, &(label, value))| {
            self.stop_rounded(
                ui::menu_item((id, index + 1), label, value == current),
                radius::INNER,
                true,
                cx,
            )
            .on_press(cx.listener(move |this, _, window, cx| {
                this.close_menu(cx);
                window.focus(&this.view.stops.handle((id, 0usize), cx));
                this.change(cx, |settings| apply(settings, value));
            }))
        }));
        let viewport = window.viewport_size();
        div()
            .relative()
            .flex_none()
            .child(button)
            // A click anywhere outside the menu closes it.
            .child(
                deferred(
                    anchored().position(point(px(0.0), px(0.0))).child(
                        div()
                            .id((id, 100usize))
                            .w(viewport.width)
                            .h(viewport.height)
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, window, cx| {
                                    this.close_menu(cx);
                                    this.view.menu_dismissed = Some(id);
                                    window.focus(&this.view.stops.handle((id, 0usize), cx));
                                    cx.notify();
                                }),
                            ),
                    ),
                )
                .with_priority(1),
            )
            .child(hang(ui::menu_opening(
                menu,
                choices.len(),
                (id, 101usize),
                self.view.motion,
            )))
            .into_any_element()
    }

    /// The installed game, and installing or reinstalling it.
    fn game_page(&self, live: bool, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let Some(game) = &self.game else {
            return vec![
                ui::group(
                    None,
                    vec![
                        ui::row(
                            None,
                            ui::titles("No game", None),
                            Some(
                                self.source_buttons(Size::Regular, live, cx)
                                    .into_any_element(),
                            ),
                        )
                        .into_any_element(),
                    ],
                )
                .into_any_element(),
            ];
        };
        let icon = match &game.icon {
            Some(icon) => img(icon.clone())
                .flex_none()
                .size(u(40.0))
                .rounded(u(radius::CONTROL))
                .object_fit(ObjectFit::Cover)
                .into_any_element(),
            None => div()
                .flex_none()
                .size(u(40.0))
                .rounded(u(radius::CONTROL))
                .bg(color(palette::FILL))
                .into_any_element(),
        };
        let installed = install::data_dir()
            .map(|dir| dir.join("game"))
            .is_some_and(|dir| game.path.starts_with(dir));
        let install_row = if installed {
            ui::row(
                None,
                ui::titles(
                    "Installed",
                    Some("Your original NUP or dump is no longer needed.".into()),
                ),
                Some(
                    self.source_buttons(Size::Regular, live, cx)
                        .into_any_element(),
                ),
            )
        } else {
            let path = game.path.clone();
            ui::row(
                None,
                ui::titles(
                    "Not installed",
                    Some("Played from its original location.".into()),
                ),
                Some(
                    self.stop(
                        ui::button(
                            "install",
                            "Install into Echora",
                            Kind::Secondary,
                            Size::Regular,
                        ),
                        live,
                        cx,
                    )
                    .on_press(
                        cx.listener(move |this, _, _, cx| this.install_game(path.clone(), cx)),
                    )
                    .into_any_element(),
                ),
            )
        };
        vec![
            ui::group(
                None,
                vec![
                    ui::row(
                        Some(icon),
                        ui::titles(game.title.clone(), Some(game.version.clone())),
                        None,
                    )
                    .into_any_element(),
                    install_row.into_any_element(),
                ],
            )
            .into_any_element(),
        ]
    }

    /// About: name, version and description, the credits in two columns,
    /// and the licence with a link to the source, all without scrolling.
    fn render_about(&self, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let (room_w, _) = self.sheet_room(window);
        let width = room_w.min(px(560.0) * (window.rem_size() / px(16.0)));
        let source = self
            .stop(
                ui::button("source", "Source code", Kind::Secondary, Size::Regular),
                true,
                cx,
            )
            .on_press(cx.listener(|_, _, _, cx| cx.open_url("https://github.com/Mars7x/echora")));
        let credit = |&(name, role): &(&'static str, &'static str)| {
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(u(2.0))
                .child(
                    div()
                        .text_size(u(text::BODY))
                        .text_color(color(palette::LABEL))
                        .truncate()
                        .child(name),
                )
                .child(
                    div()
                        .text_size(u(text::CAPTION))
                        .text_color(color(palette::SECONDARY_LABEL))
                        .child(role),
                )
        };
        let credits = div()
            .p(u(space::L))
            .flex()
            .flex_col()
            .gap(u(space::M))
            .rounded(u(radius::CARD))
            .bg(color(palette::CARD))
            .children(CREDITS.chunks(2).map(|pair| {
                div()
                    .flex()
                    .gap(u(space::L))
                    .children(pair.iter().map(credit))
            }));
        let top = self
            .drag_window(
                div()
                    .h(u(48.0))
                    .px(u(space::M))
                    .flex()
                    .items_center()
                    .justify_end(),
                cx,
            )
            .child(self.close_button(cx));
        let surface = palette::SURFACE;
        let sheet = sheet("about", width, None, surface, window.rem_size())
            .flex_col()
            .track_focus(&self.sheet_focus)
            .child(top)
            .child(
                div()
                    .px(u(space::XL + space::XS))
                    .flex()
                    .flex_col()
                    .gap(u(space::XS + 2.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(u(space::S + 2.0))
                            .child(
                                div()
                                    .text_size(u(text::LARGE_TITLE))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(color(palette::LABEL))
                                    .child("Echora"),
                            )
                            .child(
                                div()
                                    .px(u(space::S))
                                    .py(u(2.0))
                                    .rounded_full()
                                    .bg(color(palette::FILL))
                                    .text_size(u(text::CAPTION))
                                    .text_color(color(palette::LABEL))
                                    .child(env!("CARGO_PKG_VERSION")),
                            ),
                    )
                    .child(
                        div()
                            .text_size(u(text::BODY))
                            .text_color(color(palette::SECONDARY_LABEL))
                            .child(
                                "A native recompilation of The Legend of Zelda: Ocarina of \
                                 Time for Nintendo Switch 2. You need your own copy of the game.",
                            ),
                    ),
            )
            .child(
                div()
                    .px(u(space::XL))
                    .pt(u(space::L + space::XS))
                    .flex()
                    .flex_col()
                    .gap(u(space::S))
                    .child(
                        div()
                            .px(u(space::XS))
                            .text_size(u(text::CALLOUT))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(color(palette::SECONDARY_LABEL))
                            .child("Credits"),
                    )
                    .child(credits),
            )
            .child(
                div()
                    .px(u(space::XL + space::XS))
                    .py(u(space::L))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(u(space::L))
                    .child(
                        div()
                            .text_size(u(text::CAPTION))
                            .text_color(color(palette::SECONDARY_LABEL))
                            .child("GPL-3.0-or-later. Not affiliated with Nintendo."),
                    )
                    .child(source),
            );
        scrim(sheet, self.view.corner, "about-open", self.view.motion, cx)
    }
}

/// How far, in pixels, a header press must travel before it moves the
/// window, as GTK waits, so a click that wobbles stays a click.
const DRAG_THRESHOLD: f32 = 4.0;

/// The width Play, Settings and About share, so the row reads as one set.
const DOCK_BUTTON: f32 = 112.0;

/// Maximum extent of the cover above the game title.
const ART_SIZE: f32 = 168.0;

/// The window size the design is drawn for; larger windows scale it up.
const DESIGN_SIZE: (f32, f32) = (960.0, 600.0);
/// The most the UI grows on large windows.
const MAX_SCALE: f32 = 1.6;

impl Render for Launcher {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Everything sized in rems grows with the window: 16 px per rem at
        // the design size, up to 1.6 times that on large windows.
        let content =
            window.viewport_size() - gpui::size(px(WINDOW_INSET * 2.0), px(WINDOW_INSET * 2.0));
        let scale = (f32::from(content.width) / DESIGN_SIZE.0)
            .min(f32::from(content.height) / DESIGN_SIZE.1)
            .clamp(1.0, MAX_SCALE);
        window.set_rem_size(px(16.0 * scale));
        let Decorations::Client { tiling } = window.window_decorations() else {
            self.view.corner = px(0.0);
            return self.render_content(window, cx).into_any_element();
        };
        let floating = !tiling.is_tiled() && !window.is_maximized();
        let inset = px(WINDOW_INSET);
        window.set_client_inset(if floating { inset } else { px(0.0) });
        self.view.corner = if floating {
            px(radius::WINDOW)
        } else {
            px(0.0)
        };
        let content = self
            .render_content(window, cx)
            .rounded(self.view.corner)
            // The edge highlight sits on top of the art rather than as a
            // border, which would inset the art and show a dark frame.
            .when(floating, |el| {
                el.child(
                    div()
                        .absolute()
                        .inset_0()
                        .rounded(self.view.corner)
                        .border_1()
                        .border_color(color(palette::WINDOW_EDGE)),
                )
                // Faint, like the desktop's own window shadows: a soft
                // drop and a hairline that separates the edge.
                .shadow(vec![
                    BoxShadow {
                        color: Hsla::black().opacity(0.18),
                        blur_radius: px(10.0),
                        spread_radius: px(0.0),
                        offset: point(px(0.0), px(2.0)),
                    },
                    BoxShadow {
                        color: Hsla::black().opacity(0.12),
                        blur_radius: px(1.0),
                        spread_radius: px(0.0),
                        offset: point(px(0.0), px(0.0)),
                    },
                ])
            });
        div()
            .id("window")
            .size_full()
            .when(floating, |el| {
                el.p(inset)
                    .child(resize_cursor(inset))
                    // Redraw only when the pointer enters or leaves a resize
                    // edge, so the cursor updates without a frame per move.
                    .on_mouse_move(cx.listener(move |this, event: &MouseMoveEvent, window, _| {
                        let size = window.window_bounds().get_bounds().size;
                        let edge = chrome::resize_edge(event.position, inset, size);
                        if edge != this.view.resize_edge {
                            this.view.resize_edge = edge;
                            window.refresh();
                        }
                    }))
                    .on_mouse_down(MouseButton::Left, move |event, window, _| {
                        let size = window.window_bounds().get_bounds().size;
                        if let Some(edge) = chrome::resize_edge(event.position, inset, size) {
                            window.start_window_resize(edge);
                        }
                    })
            })
            .child(content)
            .into_any_element()
    }
}

/// Shows the resize cursor over the window's edges.
fn resize_cursor(inset: Pixels) -> impl IntoElement {
    canvas(
        |_, window, _| {
            window.insert_hitbox(
                Bounds::new(
                    point(px(0.0), px(0.0)),
                    window.window_bounds().get_bounds().size,
                ),
                HitboxBehavior::Normal,
            )
        },
        move |_, hitbox, window, _| {
            let size = window.window_bounds().get_bounds().size;
            let Some(edge) = chrome::resize_edge(window.mouse_position(), inset, size) else {
                return;
            };
            let cursor = match edge {
                ResizeEdge::Top | ResizeEdge::Bottom => CursorStyle::ResizeUpDown,
                ResizeEdge::Left | ResizeEdge::Right => CursorStyle::ResizeLeftRight,
                ResizeEdge::TopLeft | ResizeEdge::BottomRight => CursorStyle::ResizeUpLeftDownRight,
                ResizeEdge::TopRight | ResizeEdge::BottomLeft => CursorStyle::ResizeUpRightDownLeft,
            };
            window.set_cursor_style(cursor, &hitbox);
        },
    )
    .size_full()
    .absolute()
}

impl Launcher {
    fn render_content(&mut self, window: &mut Window, cx: &mut Context<Self>) -> gpui::Div {
        let welcome = self.game.is_none() && !self.loading && self.installing.is_none();
        self.view.stops.begin_frame();
        if std::mem::take(&mut self.refocus) {
            window.focus(&self.default_focus(cx));
        }
        div()
            .key_context("Launcher")
            .track_focus(&self.focus)
            .on_action(cx.listener(Self::play))
            .on_action(cx.listener(Self::toggle_settings))
            .on_action(cx.listener(Self::close_sheet))
            .on_action(cx.listener(Self::choose_game))
            .on_action(cx.listener(Self::focus_next))
            .on_action(cx.listener(Self::focus_prev))
            .on_action(cx.listener(|this, _: &FocusLeft, window, cx| {
                this.move_focus(Direction::Left, window, cx)
            }))
            .on_action(cx.listener(|this, _: &FocusUp, window, cx| {
                this.move_focus(Direction::Up, window, cx)
            }))
            .on_action(cx.listener(|this, _: &FocusRight, window, cx| {
                this.move_focus(Direction::Right, window, cx)
            }))
            .on_action(cx.listener(|this, _: &FocusDown, window, cx| {
                this.move_focus(Direction::Down, window, cx)
            }))
            .on_action(cx.listener(|this, _: &NextTab, window, cx| this.step_tab(1, window, cx)))
            .on_action(cx.listener(|this, _: &PrevTab, window, cx| this.step_tab(-1, window, cx)))
            // Any key press starts keyboard navigation, showing the focus
            // ring, and any mouse press ends it.
            .capture_key_down(cx.listener(|this, _: &KeyDownEvent, _, cx| {
                if !this.view.keyboard {
                    this.view.keyboard = true;
                    cx.notify();
                }
            }))
            // The pointer is back with the window, button released, once a
            // move has ended.
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                if this.view.dragging && event.pressed_button.is_none() {
                    this.view.dragging = false;
                    cx.notify();
                }
            }))
            .capture_any_mouse_down(cx.listener(|this, _, window, cx| {
                this.view.menu_dismissed = None;
                if this.view.keyboard {
                    this.view.keyboard = false;
                    cx.notify();
                }
                // Keep focus inside the launcher, so its shortcuts (Escape
                // above all) keep working after clicks on plain areas.
                if !this.focus.contains_focused(window, cx) {
                    let target = if this.sheet.is_some() {
                        &this.sheet_focus
                    } else {
                        &this.focus
                    };
                    window.focus(target);
                }
            }))
            .size_full()
            .relative()
            .overflow_hidden()
            .font_family(self.view.font.clone())
            .text_size(u(text::BODY))
            .child(self.render_background())
            .when(welcome || self.installing.is_some(), |el| {
                el.child(self.render_setup(cx))
            })
            .child(self.render_title_bar(window, cx))
            .map(|el| {
                let toast = self.view.notice.clone().map(|notice| {
                    ui::appear(
                        ui::toast(notice),
                        ElementId::Name(format!("toast-{}", self.view.notice_generation).into()),
                        space::S,
                        self.view.motion,
                    )
                });
                if self.loading || self.installing.is_some() {
                    return el;
                }
                let el = if let Some(game) = &self.game {
                    let height = f32::from(window.viewport_size().height) * 16.0
                        / f32::from(window.rem_size());
                    let edge = (height - 340.0).clamp(0.0, ART_SIZE);
                    let art = game.icon.clone().filter(|_| edge > 0.0).map(|icon| {
                        img(icon)
                            .flex_none()
                            .size(u(edge))
                            .rounded(u(radius::DOCK))
                            .object_fit(ObjectFit::Cover)
                    });
                    el.child(
                        div()
                            .absolute()
                            .top(px(48.0))
                            .bottom(u(76.0))
                            .left_0()
                            .right_0()
                            .flex()
                            .flex_col()
                            .items_center()
                            .justify_center()
                            .child(ui::appear(
                                div()
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .gap(u(space::L))
                                    .children(art)
                                    .child(self.render_hero(cx)),
                                "hero-in",
                                space::L,
                                self.view.motion,
                            )),
                    )
                } else {
                    el
                };
                el.child(
                    div()
                        .absolute()
                        .left_0()
                        .right_0()
                        .bottom(u(space::L))
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(u(space::M))
                        .children(toast)
                        .child(ui::appear(
                            div().child(self.render_dock(cx)),
                            "dock-in",
                            space::L,
                            self.view.motion,
                        )),
                )
            })
            .when_some(self.sheet, |el, sheet| {
                el.child(match sheet {
                    Sheet::Settings => self.render_settings(window, cx),
                    Sheet::About => self.render_about(window, cx),
                })
            })
            .child(self.view.stops.ring(self.view.keyboard, self.view.motion))
    }
}
