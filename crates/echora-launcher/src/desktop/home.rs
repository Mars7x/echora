//! The selected game and one primary action.

use super::*;
use skaera::{AnyElement, Div, FontWeight, ObjectFit, Role, Stateful, img};
use widgets::{Button, ProgressBar, Spinner, StatusPage, icon, style::radius};

fn detail(label: impl Into<SharedString>, style: &Style) -> Div {
    div()
        .text_size(text::SECONDARY.px())
        .line_height(text::SECONDARY.line_px())
        .font_weight(FontWeight::NORMAL)
        .text_color(style.muted)
        .child(label.into())
}

fn progress((stage, percent): (&'static str, Option<u8>), style: &Style) -> Div {
    let content = div()
        .flex()
        .flex_col()
        .items_center()
        .w(px(232.))
        .max_w_full()
        .gap(px(space::S));
    if let Some(percent) = percent {
        content.child(format!("{stage} {percent}%")).child(
            ProgressBar::new(f32::from(percent) / 100.)
                .id("progress")
                .label(stage)
                .glide("progress-fill")
                .build(style),
        )
    } else {
        content
            .child(
                Spinner::new("working", metrics::control_height(false), style.accent).label(stage),
            )
            .child(stage)
    }
}

impl Launcher {
    fn primary(&self, id: &'static str, button: Button, style: &Style, cx: &App) -> Stateful<Div> {
        let button = button.primary().pill();
        let radius = button.radius();
        self.view.ring.control(
            button.build(style).debug_selector(move || id.into()),
            id.into(),
            radius,
            cx,
        )
    }

    pub(super) fn home(&self, width: f32, style: &Style, cx: &mut Context<Self>) -> Div {
        let layout = breakpoints::Layout::of(width);
        let content = if self.loading {
            progress(("Checking game…", None), style).into_any_element()
        } else if let Some(install) = &self.installing {
            progress(install.status(), style).into_any_element()
        } else if let Some(game) = &self.game {
            self.game_view(game, width, style, cx)
        } else {
            let open = Button::new("choose")
                .label("Open file…")
                .on_click(cx.listener(|this, _, _, cx| this.pick(false, cx)));
            StatusPage::new("empty", "Choose a game")
                .compact(true)
                .narrow(layout.collapsed())
                .icon("input-gaming")
                .description("Open your NUP file or game folder to install it in Echora.")
                .child(self.primary("choose", open, style, cx))
                .child(
                    Button::new("choose-folder")
                        .label("Open folder…")
                        .on_click(cx.listener(|this, _, _, cx| this.pick(true, cx))),
                )
                .into_any_element()
        };
        div()
            .w_full()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .py(px(space::XL))
            .child(motion::appear(
                "page",
                (self.loading, self.installing.is_some(), self.game.is_some()),
                content,
            ))
    }

    fn game_view(
        &self,
        game: &Game,
        width: f32,
        style: &Style,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let compact = width <= breakpoints::PHONE;
        let column = (width - 2. * space::XL).clamp(0., 440.);
        let edge = column.min(if compact { 128. } else { 168. });
        let art = if let Some(cover) = &game.icon {
            img(cover.clone())
                .size(px(edge))
                .rounded(px(radius::CONTROL))
                .object_fit(ObjectFit::Cover)
                .into_any_element()
        } else {
            icon("input-gaming", edge * 0.5)
                .text_color(style.muted)
                .into_any_element()
        };
        let (series, name) = split_title(&game.title);
        let size = if compact {
            text::TITLE_2
        } else {
            text::TITLE_1
        };
        let title = div()
            .flex()
            .flex_col()
            .gap(px(space::XS))
            .w_full()
            .when_some(series, |title, series| title.child(detail(series, style)))
            .child(
                div()
                    .id("title")
                    .debug_selector(|| "title".into())
                    .role(Role::Heading)
                    .aria_level(1)
                    .aria_label(game.title.clone())
                    .text_size(size.px())
                    .line_height(size.line_px())
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(name),
            );
        let actions = if let Some(preparation) = &self.preparing {
            progress(preparation.step().status(), style).into_any_element()
        } else if self.running {
            detail("Game running", style).into_any_element()
        } else {
            let play = Button::new("play")
                .label("Play")
                .on_click(cx.listener(|this, _, window, cx| this.play(&Play, window, cx)));
            self.primary("play", play, style, cx).into_any_element()
        };
        div()
            .id("game-home")
            .debug_selector(|| "game-home".into())
            .flex()
            .flex_col()
            .w(px(column))
            .gap(px(space::L))
            .items_center()
            .text_center()
            .child(art)
            .child(title)
            .child(actions)
            .into_any_element()
    }
}
