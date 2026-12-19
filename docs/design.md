# Launcher design

The Linux launcher follows the [Skaera human interface guidelines](https://github.com/Mars7x/skaera/blob/08c5b0c64c3e422d4fbed48b7b63aed3348107a7/docs/hig.md).
Skaera targets Wayland. Other platforms keep the GPUI frontend. Both
frontends use one implementation of installation, settings storage,
controller input and process management in `echora-launcher`.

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

The main menu opens Settings, Keyboard shortcuts and About Echora. Changes
to settings are saved immediately. First launch shows preparation progress
in place of Play. Errors stay visible until dismissed.

## Input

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

## Maintenance

Use Skaera widgets for controls, focus, motion, scrolling, overlays and
window decorations. Keep the game artwork as content.
The launcher takes its accent, contrast, text scale and motion preference
from the desktop. The settings switcher moves to the bottom on small screens.

`cargo test -p echora-launcher` exercises the Linux view with synthetic
metadata. It also runs `scripts/check-nothing-custom.sh` on the Skaera
frontend. Check the real window at desktop and phone widths after changes.
