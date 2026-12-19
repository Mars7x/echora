//! Main menu and dialogs. Accelerator labels have one source for the
//! popover and the searchable shortcuts dialog.

use super::*;
use skaera::AnyElement;
use widgets::{
    AboutDialog, ButtonRole, Menu, MenuButton, MenuItem, ShortcutsDialog, ShortcutsItem,
    ShortcutsSection,
    about::{self, CreditGroup},
    icon,
};

pub(super) const FILE: (&str, &str) = ("Open file…", "Ctrl+O");
pub(super) const FOLDER: (&str, &str) = ("Open folder…", "Ctrl+Shift+O");
const SETTINGS: (&str, &str) = ("Settings", "Ctrl+,");
const SHORTCUTS: (&str, &str) = ("Keyboard shortcuts", "Ctrl+?");
const QUIT: (&str, &str) = ("Quit", "Ctrl+Q");

fn shortcuts() -> [ShortcutsSection; 2] {
    [
        ShortcutsSection::new("Echora").items(
            [FILE, FOLDER, SETTINGS, SHORTCUTS, QUIT]
                .map(|(label, keys)| ShortcutsItem::new(label, keys)),
        ),
        ShortcutsSection::new("Navigation")
            .item(ShortcutsItem::new("Next section", "Tab"))
            .item(ShortcutsItem::new("Previous section", "Shift+Tab"))
            .item(ShortcutsItem::new("Activate", "Enter").or("Space"))
            .item(ShortcutsItem::new("Go back", "Esc").or("Alt+Left"))
            .item(ShortcutsItem::new("Next settings page", "Ctrl+Tab"))
            .item(ShortcutsItem::new(
                "Previous settings page",
                "Ctrl+Shift+Tab",
            )),
    ]
}

impl Launcher {
    pub(super) fn pick(&mut self, directory: bool, cx: &mut Context<Self>) {
        if !self.busy() && self.sheet.is_none() {
            self.choose_source(directory, cx);
        }
    }

    pub(super) fn request_dialog(
        &mut self,
        sheet: Sheet,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.sheet == Some(sheet) {
            self.dismiss(window, cx);
        } else if self.sheet.is_none() {
            self.return_focus = window.focused(cx);
            self.sheet = Some(sheet);
            self.reset_menu();
            cx.notify();
        }
    }

    pub(super) fn dismiss(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.view.chooser.take().is_none() {
            self.sheet = None;
            let target = self
                .return_focus
                .take()
                .unwrap_or_else(|| self.default_focus(cx));
            window.focus(&target);
        }
        cx.notify();
    }

    pub(super) fn main_menu(&self, cx: &Context<Self>) -> MenuButton {
        let target = cx.entity().downgrade();
        let show = |sheet| {
            let target = target.clone();
            move |window: &mut Window, cx: &mut App| {
                let _ = target.update(cx, |this, cx| this.request_dialog(sheet, window, cx));
            }
        };
        let open = |directory| {
            let target = target.clone();
            move |_: &mut Window, cx: &mut App| {
                let _ = target.update(cx, |this, cx| this.pick(directory, cx));
            }
        };
        let mut menu = Menu::new();
        if !self.busy() {
            menu = menu
                .item(
                    MenuItem::new("open-file", FILE.0)
                        .shortcut(FILE.1)
                        .on_activate(open(false)),
                )
                .item(
                    MenuItem::new("open-folder", FOLDER.0)
                        .shortcut(FOLDER.1)
                        .on_activate(open(true)),
                );
        }
        menu = menu
            .section(
                None::<&str>,
                Menu::new()
                    .item(
                        MenuItem::new("settings", SETTINGS.0)
                            .shortcut(SETTINGS.1)
                            .on_activate(show(Sheet::Settings)),
                    )
                    .item(
                        MenuItem::new("shortcuts", SHORTCUTS.0)
                            .shortcut(SHORTCUTS.1)
                            .on_activate(show(Sheet::Shortcuts)),
                    )
                    .item(MenuItem::new("about", "About Echora").on_activate(show(Sheet::About)))
                    .item(
                        MenuItem::new("source", "Source code")
                            .icon("external-link")
                            .on_activate(|_, cx| cx.open_url(env!("CARGO_PKG_REPOSITORY"))),
                    ),
            )
            .section(
                None::<&str>,
                Menu::new().item(
                    MenuItem::new("quit", QUIT.0)
                        .shortcut(QUIT.1)
                        .on_activate(|_, cx| cx.quit()),
                ),
            );
        MenuButton::new("main-menu")
            .icon("open-menu")
            .label("Main menu")
            .role(ButtonRole::Flat)
            .focus_ring(&self.view.ring)
            .menu(menu)
    }

    pub(super) fn dialog(
        &self,
        width: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let (&sheet, phase) = self.view.dialog.shown()?;
        let view = cx.entity().downgrade();
        let close = move |window: &mut Window, cx: &mut App| {
            let _ = view.update(cx, |this, cx| this.dismiss(window, cx));
        };
        let phone = width <= breakpoints::PHONE;
        let ring = &self.view.ring;
        Some(match sheet {
            Sheet::Settings => self
                .preferences(width, cx)
                .phase(phase)
                .focus_ring(ring)
                .on_close(close)
                .into_any_element(),
            Sheet::Shortcuts => ShortcutsDialog::new("shortcuts-dialog")
                .title(SHORTCUTS.0)
                .sections(shortcuts())
                .sheet(phone)
                .phase(phase)
                .focus_ring(ring)
                .on_close(close)
                .into_any_element(),
            Sheet::About => AboutDialog::new("about-dialog")
                .icon_element(icon("input-gaming", 64.))
                .name("Echora")
                .tagline("A native game launcher for Linux")
                .version(env!("CARGO_PKG_VERSION"))
                .developer("Andrew Slaiman (Mars7x)")
                .release_notes(about::recent_changes(
                    include_str!("../../CHANGELOG.md"),
                    3,
                    3,
                ))
                .system_details(about::system_details(
                    concat!("Echora ", env!("CARGO_PKG_VERSION")),
                    window,
                    cx,
                ))
                .credits([
                    CreditGroup::new(
                        "Launcher",
                        [
                            "Skaera, based on GPUI by Zed Industries",
                            "Inter and Lucide",
                        ],
                    ),
                    CreditGroup::new("Shader instruction references", ["Lichii and Mesa’s NAK"]),
                    CreditGroup::new(
                        "Game formats",
                        ["a55uka/nup", "Switchbrew, libnx and Atmosphère"],
                    ),
                ])
                .legal("Free software under the GNU GPL, version 3 or later.")
                .sheet(phone)
                .phase(phase)
                .focus_ring(ring)
                .on_close(close)
                .into_any_element(),
        })
    }
}
