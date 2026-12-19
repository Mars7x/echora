//! The four settings pages share the same values as the CLI. The chooser
//! always shows the stored value, including resolutions set outside the UI.

use super::*;
use widgets::{
    ActionRow, ButtonRow, ComboRow, Menu, MenuItem, PopoverMenu, PreferencesDialog,
    PreferencesGroup, PreferencesPage, SwitchRow,
    preferences::{PageTab, dialog},
};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Choice {
    Mode,
    Resolution,
    Cores,
}

impl Choice {
    fn label(self) -> &'static str {
        match self {
            Self::Mode => "Window mode",
            Self::Resolution => "Internal resolution",
            Self::Cores => "CPU cores",
        }
    }
    fn id(self) -> &'static str {
        match self {
            Self::Mode => "window-mode",
            Self::Resolution => "resolution",
            Self::Cores => "cores",
        }
    }
}

fn selected<T: PartialEq>(options: &[(&'static str, T)], value: T) -> Option<&'static str> {
    options
        .iter()
        .find(|(_, v)| v == &value)
        .map(|(name, _)| *name)
}

fn radio_menu<T: Copy + PartialEq + 'static>(
    options: &[(&'static str, T)],
    current: T,
    apply: fn(&mut Settings, T),
    cx: &Context<Launcher>,
) -> Menu {
    Menu::new().items(options.iter().enumerate().map(|(i, &(label, value))| {
        let target = cx.entity().downgrade();
        MenuItem::radio(format!("value-{i}"), label, current == value).on_activate(move |_, cx| {
            let _ = target.update(cx, |this, cx| {
                this.reset_menu();
                this.change(cx, |settings| apply(settings, value));
            });
        })
    }))
}

impl Launcher {
    pub(super) fn choice_menu(&self, cx: &Context<Self>) -> Option<PopoverMenu> {
        let (choice, bounds) = self.view.chooser?;
        let menu = match choice {
            Choice::Mode => radio_menu(
                &WINDOW_MODES,
                self.settings.display.window_mode,
                |s, v| s.display.window_mode = v,
                cx,
            ),
            Choice::Resolution => radio_menu(
                &RESOLUTIONS,
                self.settings.display.internal_resolution,
                |s, v| s.display.internal_resolution = v,
                cx,
            ),
            Choice::Cores => radio_menu(
                &CPU_CORES,
                self.settings.cpu.workers,
                |s, v| s.cpu.workers = v,
                cx,
            ),
        };
        let target = cx.entity().downgrade();
        Some(
            PopoverMenu::new("choice-menu", menu)
                .label(choice.label())
                .anchor(bounds)
                .keyboard(true)
                .on_close(move |_, cx| {
                    let _ = target.update(cx, |this, cx| {
                        this.reset_menu();
                        cx.notify();
                    });
                }),
        )
    }

    fn display_settings(&self, cx: &Context<Self>) -> PreferencesGroup {
        let combo = |choice: Choice, label: SharedString| {
            ComboRow::new(choice.id(), choice.label(), label)
                .open(
                    self.view
                        .chooser
                        .is_some_and(|(active, _)| active == choice),
                )
                .on_open(cx.listener(move |this, bounds, _, cx| {
                    this.view.chooser = Some((choice, *bounds));
                    cx.notify();
                }))
        };
        let display = &self.settings.display;
        let mode = selected(&WINDOW_MODES, display.window_mode).unwrap_or("Custom");
        let resolution: SharedString = match display.internal_resolution {
            InternalResolutionSetting::Height { height } => format!("{height}p").into(),
            InternalResolutionSetting::Scale { percent } => format!("{percent}%").into(),
            InternalResolutionSetting::MatchOutput => "Window".into(),
        };
        let cores = selected(&CPU_CORES, self.settings.cpu.workers).unwrap_or("Custom");
        PreferencesGroup::new()
            .row(combo(Choice::Mode, mode.into()))
            .row(combo(Choice::Resolution, resolution))
            .row(combo(Choice::Cores, cores.into()).subtitle("Auto uses up to six cores."))
    }

    fn game_settings(&self, mut page: PreferencesPage, cx: &Context<Self>) -> PreferencesPage {
        let mut group = PreferencesGroup::new();
        if let Some(game) = &self.game {
            group = group.row(
                ActionRow::new(game.title.clone())
                    .id("installed-game")
                    .subtitle(game.version.clone()),
            );
            let installed =
                install::data_dir().is_some_and(|dir| game.path.starts_with(dir.join("game")));
            if installed {
                group = group.row(
                    ActionRow::new("Installed in Echora")
                        .id("installed")
                        .subtitle("You can play without the original file or folder."),
                );
            } else if !self.busy() {
                let path = game.path.clone();
                group = group.row(
                    ButtonRow::new("install", "Playing from the original location", "Install")
                        .on_click(
                            cx.listener(move |this, _, _, cx| this.install_game(path.clone(), cx)),
                        ),
                );
            }
        }
        if !self.busy() {
            group = group
                .row(
                    ActionRow::new(super::dialogs::FILE.0)
                        .id("settings-file")
                        .on_click(cx.listener(|this, _, _, cx| this.choose_source(false, cx))),
                )
                .row(
                    ActionRow::new(super::dialogs::FOLDER.0)
                        .id("settings-folder")
                        .on_click(cx.listener(|this, _, _, cx| this.choose_source(true, cx))),
                );
        } else if self.game.is_none() {
            group = group.row(ActionRow::new("Checking game files…").id("checking-game"));
        }
        page = page.group(group);
        if self.game.is_some() {
            let options = &self.settings.addons.ocarina_of_time;
            page = page.group(
                PreferencesGroup::new()
                    .heading("Add-ons")
                    .row(
                        SwitchRow::new(
                            "dynamic-resolution",
                            "Dynamic resolution",
                            options.dynamic_resolution,
                        )
                        .subtitle("Let the game adjust its 3D resolution.")
                        .on_toggle(cx.listener(|this, &on, _, cx| {
                            this.change(cx, |s| s.addons.ocarina_of_time.dynamic_resolution = on)
                        })),
                    )
                    .row(
                        SwitchRow::new("smaa", "SMAA", options.smaa)
                            .subtitle("Smooth edges with the game’s anti-aliasing pass.")
                            .on_toggle(cx.listener(|this, &on, _, cx| {
                                this.change(cx, |s| s.addons.ocarina_of_time.smaa = on)
                            })),
                    )
                    .row(
                        SwitchRow::new("sharpening", "Sharpening", options.sharpening)
                            .subtitle("Sharpen the final image.")
                            .on_toggle(cx.listener(|this, &on, _, cx| {
                                this.change(cx, |s| s.addons.ocarina_of_time.sharpening = on)
                            })),
                    ),
            );
        }
        page
    }

    pub(super) fn step_tab(&mut self, step: isize, cx: &mut Context<Self>) {
        if self.sheet == Some(Sheet::Settings) {
            self.select_tab(self.settings_tab.step(step), cx);
        }
    }

    fn select_tab(&mut self, tab: SettingsTab, cx: &mut Context<Self>) {
        self.settings_tab = tab;
        self.reset_menu();
        self.view.settings_scroll.set_offset(Default::default());
        cx.notify();
    }

    pub(super) fn preferences(&self, width: f32, cx: &Context<Self>) -> PreferencesDialog {
        let sheet = width < breakpoints::SPLIT;
        let pages = SettingsTab::ALL.map(|tab| {
            let (id, symbol) = match tab {
                SettingsTab::Game => ("game", "input-gaming"),
                SettingsTab::Display => ("display", "video-display"),
                SettingsTab::Controls => ("controls", "input-keyboard"),
                SettingsTab::Launcher => ("launcher", "preferences-desktop"),
            };
            PageTab::new(id, tab.label(), symbol)
        });
        let index = SettingsTab::ALL
            .iter()
            .position(|&tab| tab == self.settings_tab)
            .unwrap_or(0);
        let scroll = &self.view.settings_scroll;
        let page = PreferencesPage::new("options", dialog::content_width(width, sheet))
            .track_scroll(scroll);
        let page = match self.settings_tab {
            SettingsTab::Game => self.game_settings(page, cx),
            SettingsTab::Display => page.group(self.display_settings(cx)),
            SettingsTab::Controls => {
                let vibration =
                    SwitchRow::new("vibration", "Vibration", self.settings.input.vibration)
                        .on_toggle(cx.listener(|this, &on, _, cx| {
                            this.change(cx, |s| s.input.vibration = on)
                        }));
                page.group(PreferencesGroup::new().row(vibration))
            }
            SettingsTab::Launcher => {
                let skip = SwitchRow::new("skip", "Skip launcher", self.settings.launcher.skip)
                    .subtitle("Start the game directly. Choose Open launcher from Echora’s app menu to come back.")
                    .on_toggle(cx.listener(|this, &on, _, cx| {
                        this.change(cx, |s| s.launcher.skip = on)
                    }));
                page.group(PreferencesGroup::new().row(skip))
            }
        };
        let content = ScrolledWindow::new("settings-scroll", scroll, &self.view.settings_bar)
            .shadows(false, false)
            .list(page);
        PreferencesDialog::new("preferences", "Settings")
            .pages(pages)
            .shown(index)
            .sheet(sheet)
            .scroll(scroll)
            .content(motion::appear("settings-page", index, content))
            .on_page(cx.listener(|this, index: &usize, _, cx| {
                this.select_tab(SettingsTab::ALL[*index], cx)
            }))
    }
}
