# Launcher design

The launcher uses Skaera 2026.12.27 on Wayland and follows the [Skaera human interface guidelines](https://github.com/Mars7x/skaera/blob/320217b8c00312e7fbe4ce351db9c66229cecc5b/docs/hig.md).
`echora-launcher` handles installation, settings storage, controller input
and starting the game.

## Startup

Once installed and prepared, the game opens directly. This also applies
to old configurations that set `launcher.skip = false`. The normal path
never creates a setup window or connects to the desktop. When a build
is needed, show its progress and start the game as soon as it finishes.
Close setup before waiting for the game to exit. A failed direct launch
returns to setup with a reason, without retrying in a loop.

The existing **Open launcher** action runs `echora-launcher --show`.
Use this for an explicit visit to setup, including switching games.

## Setup

**Centred design, chosen from mockups.** Put the selected game's artwork,
title and Play button in one centred column. Use the compact version on
phone widths. Let the page scroll if the content needs more height. Version
and installation details live in Settings. The game handles save selection.
The launcher never opens save files. Without a game, the page offers a
file and a folder chooser.

The main menu starts with file and folder actions when available, followed
by Source code and Quit. The last group always contains Keyboard shortcuts,
About Echora and Settings, in that order. Changes to settings are saved immediately. First launch shows preparation progress
in place of Play. Errors stay visible until dismissed.

Skaera handles Tab and Shift+Tab between the header and content of
`ToolbarView`. Its dialogs restore the previous focus and schedule their
own animation frames. The launcher moves focus to the default action
when installation replaces the previous controls. The view tests check
menu order, focus restoration, controller navigation and layout at
360 and 920 points.

## Setup controls

| Action | Keyboard | Controller |
| --- | --- | --- |
| Move between sections | Tab or Shift+Tab | − moves forward |
| Move between controls | Arrows | D-pad or left stick |
| Activate | Enter or Space | A |
| Go back | Escape or Alt+Left | B |
| Settings | Ctrl+, | + |
| Next or previous settings page | Ctrl+Tab or Ctrl+Shift+Tab | R or L, ZR or ZL |
| Open a file or folder | Ctrl+O or Ctrl+Shift+O | |
| Keyboard shortcuts | Ctrl+? | |
| Quit | Ctrl+Q | |

## System Options during play

The game window presents System Options over a dimmed, softened copy of
the last scene. Up and down select a row, left and right change its value.
The panel alongside it describes the setting and any restart requirement.
The prompts at the bottom follow the last input device.

| Action | Keyboard | Controller |
| --- | --- | --- |
| Open System Options | Esc or Ctrl+, | Hold + and − together |
| Select and adjust | Arrows or I, J, K, L | D-pad or left stick |
| Restore defaults in the draft | R | Y |
| Apply and resume | Enter or X | A |
| Discard and resume | Esc, Backspace or Z | B |

Apply saves the settings in the same file as setup. Volume, vibration,
window mode and vertical sync take effect when play resumes. Render
resolution and CPU cores take effect on the next start. Supported builds
also offer anti-aliasing and sharpening during play and a dynamic
resolution switch for the next start. Hidden settings survive a reset.

The menu is a runtime feature. It leaves the game's own options and save
screens intact. It needs no translated instruction addresses or game
artwork. The game-specific switches use the same build checks as setup.

## Maintenance

Use Skaera widgets for controls, focus, motion, scrolling, overlays and
window decorations. Keep the game artwork as content.
The launcher takes its accent, contrast, text scale and motion preference
from the desktop. The settings switcher moves to the bottom on small screens.

`cargo test -p echora-launcher` exercises the Linux view with synthetic
metadata. It also runs `scripts/check-nothing-custom.sh` on the Skaera
frontend. Check the real window at desktop and phone widths after changes.
