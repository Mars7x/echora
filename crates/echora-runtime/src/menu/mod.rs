//! A host options page displayed inside the game. While it is open, the
//! presenter owns an independent image. It services input without running
//! additional guest presents or writing anything to the game's textures.

mod input;
mod paint;
mod state;

pub(crate) use input::Input;

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use echora_config::VsyncMode;
use echora_gpu::{ash::vk::PresentModeKHR as Mode, present::Presenter, renderer::Renderer};

use crate::addons::GraphicsAddons;
use crate::window::{STOP_REQUESTED, Shared};

pub(crate) fn present_modes(sync: VsyncMode) -> &'static [Mode] {
    match sync {
        VsyncMode::On => &[Mode::MAILBOX],
        VsyncMode::Adaptive => &[Mode::FIFO_RELAXED],
        VsyncMode::Off => &[Mode::IMMEDIATE, Mode::MAILBOX],
    }
}

pub(crate) fn show(
    window: &Shared,
    renderer: &mut Renderer,
    presenter: &mut Presenter,
    texture: u64,
    addons: &mut GraphicsAddons,
) -> Result<(), String> {
    let mut frame = None;
    let result = show_until_closed(window, renderer, presenter, texture, addons, &mut frame);
    if let Some(key) = frame {
        renderer.discard_target(key);
    }
    window.menu.close();
    // Scripted runs bypass keyboard sampling. Re-arm the shortcut here
    // since no live controller sample can reach the game in that mode.
    if std::env::var_os("ECHORA_AUTO_PRESS").is_some() {
        window.menu.capture(0, 0);
    }
    result
}

fn show_until_closed(
    window: &Shared,
    renderer: &mut Renderer,
    presenter: &mut Presenter,
    texture: u64,
    addons: &mut GraphicsAddons,
    frame: &mut Option<u64>,
) -> Result<(), String> {
    // Read just one small backdrop. A queued read preserves the colour
    // encoding of both sRGB and UNORM display targets.
    let (w, h) = paint::BACKDROP;
    let token = renderer.queue_thumbnail_read(texture, w, h)?;
    renderer.flush()?;
    let backdrop = renderer
        .take_reads(&[token])
        .remove(&token)
        .ok_or("could not read the settings backdrop")?;
    let mut art = paint::Artwork::new(backdrop)?;
    let mut menu = state::Menu::open(echora_config::default_path(), addons.supported);
    let initial_mode = menu.settings.display.window_mode;
    let pads = std::env::var_os("ECHORA_GAMEPAD").is_none_or(|v| v != "0")
        && std::env::var_os("ECHORA_AUTO_PRESS").is_none();
    let held = || {
        if pads {
            crate::input::gamepads().state().buttons
        } else {
            0
        }
    };
    let mut buttons = input::Buttons::new(held());
    let mut size = window.size();
    let mut last = Instant::now();
    let mut dirty = true;

    while !STOP_REQUESTED.load(Ordering::Relaxed) {
        if let Some(action) = window.menu.next(&mut buttons, held()) {
            if menu.handle(action) {
                if menu.changed() {
                    let next = &menu.settings;
                    crate::settings::apply(next);
                    if initial_mode != next.display.window_mode {
                        window.set_mode(next.display.window_mode);
                    }
                    presenter.prefer_modes(present_modes(next.display.vsync));
                    addons.apply(&next.addons.ocarina_of_time);
                }
                break;
            }
            dirty = true;
        }
        // Only paint and upload on changes. Re-present after resizes or
        // an acquisition timeout even if the player hasn't moved focus.
        let current = window.size();
        if dirty || current != size || last.elapsed() >= Duration::from_millis(100) {
            if dirty {
                let image = art.paint(&menu, window.menu.controller());
                *frame = Some(renderer.stage_overlay(
                    texture,
                    image.width(),
                    image.height(),
                    image.data(),
                )?);
                dirty = false;
            }
            if let Some(key) = *frame {
                renderer.present(presenter, key, current)?;
            }
            size = current;
            last = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(8));
    }
    Ok(())
}
