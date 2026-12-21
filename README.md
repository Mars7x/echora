# Echora

[![CI](https://img.shields.io/github/actions/workflow/status/Mars7x/echora/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/Mars7x/echora/actions/workflows/ci.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue?style=flat-square)](LICENSE)
![Written in pure Rust](https://img.shields.io/badge/written%20in-pure%20Rust-orange?style=flat-square)
![Status: experimental](https://img.shields.io/badge/status-experimental-red?style=flat-square)

Echora is a native recompilation of the Nintendo Switch 2 release of *The
Legend of Zelda: Ocarina of Time*. Rather than emulating the console, it
translates the game's ARM code into Rust ahead of time, compiles it to native
code, and runs it on a reimplementation of the Switch's operating system and
graphics.

> [!CAUTION]
> Echora reaches early gameplay on Linux. It runs well below full speed in
> the forest and can hang, crash or render incorrectly. Manual Linux runs
> have loaded an existing save and played into the village. Please do not report
> gameplay problems as bugs for now.

Echora is a personal project that I build for my own enjoyment, thus there may be periods I am not working on it, usually due to university. It doesn't
include any game code, assets or keys, so you'll need your own copy of the
game.

> [!IMPORTANT]
> Echora is made with the help of AI.

## Status

Echora runs the game's code with its own shader translator and plays the
game's audio. The opening movie runs above 60 FPS, and the first 3D scene
runs at about 23 FPS by default and about 26 FPS with the faster code
generation that is still opt-in.

What works today:

- Echora reads and checks your NUP file or dump, and translates the whole
  game, 17.6 million discovered instructions, into native code. The first
  launch builds that translation. Later launches reuse it.
- The translated game runs. It boots through the system services, takes
  input, and gets through New Game and the opening movie into its first 3D
  scene. Manual Linux runs have also loaded a save, moved through the forest
  and entered the village.
- Echora's own shader translator, written in Rust, is the only shader
  translator Echora uses. It translates 34,264 of the 34,275 GPU programs
  captured from the game so far. A program it can't translate yet no longer
  stops the game: its draws are skipped and the run reports which program it
  was.
- The first 3D scene is drawn: the forest floor with its ground cover,
  plants, fireflies, mist with shafts of light, the canopy, and the Great
  Deku Tree, lit and shadowed by the game's own passes. The opening
  dialogue subtitles render.
- Sound. The game's audio renderer is mixed, with its voices, mixes and
  effects, and played through your sound device (the launcher turns it on).
- The game's threads run on up to six CPU cores by default, and the game's
  GPU commands are turned into Vulkan work on a thread of their own.
- Setup installs the game. Later launches go straight to the game.
  Press **Esc** or hold **+ and −** together on a controller to open
  **System Options** while playing.

What doesn't work yet:

- Water and fog don't match the console yet. They are being compared
  against real-hardware footage of the same scenes. In a matched live
  frame, foreground water reflections have less color and a nearby leaf
  patch exposes more brown ground. Shader traces now
  wait for GPU writes and distinguish new texture samples from values
  retained since an earlier report. The patched renderer reached present
  10,700 on Radeon in a bounded run through the opening forest.
- A full playthrough remains unverified. Early gameplay can still hang or
  crash, and memory use has grown during the flight through Kokiri Forest.
  The renderer now retires finalized uploads, releases shared image
  archives after their last use, and preserves untouched blocks when
  drawing or clearing part of a compressed texture. Large packed color
  textures can upload in bands through the existing staging ring. This
  path also decodes oversized guest mip levels in bands. A readback test
  checks raw and compressed images across band boundaries and through the
  final partial row. A Radeon run through present 10,600 confirmed that the
  192 MiB forest texture used this path. Memory growth later in the opening
  still needs measurement.
- Sustained 60 FPS. In a [Wayland test](docs/limitations.md#direct-launch-on-wayland)
  on a Ryzen 7 5800X3D and Radeon RX 9070 XT, the forest route averaged
  14.96 FPS with the standard host and 17.14 FPS with profile feedback.
  The slowest frame still took 203 ms with the trained build.
  [Memory and timing measurements](docs/research.md#memory-pressure-and-replay-cost)
  cover a second save in the village and on the trail.
- Echora supports Linux x86-64. The [platform notes](docs/limitations.md#platforms)
  cover host memory requirements and what CI checks.

These figures come from update 1.1.1 (`0400486024DEC000` v131072) on an AMD
RX 9070 XT. The [roadmap](docs/roadmap.md) and
[known limitations](docs/limitations.md) go into more detail.

## Approach

Echora is not an emulator. The game's ARM code is translated into native code
before it runs, so nothing interprets or recompiles instructions while you
play. The console's hardware is not simulated either: Echora implements the
operating system and graphics API the game calls, and draws with your PC's own
GPU through Vulkan.

I want Echora to behave like the console rather than work around it. It
reimplements the Switch's kernel, system services and NVN graphics API and
leaves the game's own code alone. When the game asks for something that is not
supported yet, the run stops and reports exactly what was missing instead of
pretending it worked. The one exception is a GPU program the shader
translator can't handle yet: its draws are skipped and reported, so the game
can keep going. The translated code is tested against a reference
interpreter written from Arm's specification, and the game is read straight
from your NUP file or dump without unpacking it.

Anything that goes beyond what the console does, such as frame rates above
60 or ultrawide, will be kept in a separate layer of enhancements that can be
turned off.

Echora is written in pure Rust. Like any PC program it uses the system's own
libraries for graphics, sound, input and windows, and the Zstandard library
it reads the game's compressed files with. The CPU video decoder it falls
back on when a GPU can't decode the movies keeps hand-written assembly for
speed.

This is slower than taking shortcuts. A port can get a game running sooner
by replacing the game's own copies of Nintendo's libraries with PC code, or
by patching the game where something doesn't work yet. Echora does neither:
the game's libraries run translated, as on the console, and everything
beneath them is implemented. So each missing piece has to be found and built
properly, and speed work has to make faithful code fast instead of skipping
it. Writing it all in Rust from first principles, from the shader translator
to an exact model of the CPU's floating-point behaviour, adds to that. In
return, almost none of the work is specific to Ocarina of Time, so it carries
over to other Switch 2 games.

## How it works

1. Echora reads your NUP file or dump, verifies it and loads the game's
   executables.
2. It discovers the game's ARM code and emits it as Rust, one crate per 64 KiB
   region, which is then compiled to native code.
3. The running game talks to Echora's implementation of the Switch kernel and
   system services.
4. NVN graphics calls are replayed on Vulkan, with the console's shaders
   translated to SPIR-V by Echora's own translator, and movies are decoded on
   the GPU's video engine.

See the [architecture notes](docs/architecture.md) for how the crates fit
together.

## What I'm working on

The game's GPU programs are written for the Switch 2's NVIDIA GPU and have to
be translated into shaders your PC's GPU can run. Echora first used a C++
shader recompiler from the Switch emulator world. It got the title screen and
the opening movie on screen, but after the movie it turned out to be the
source of the hardest bugs: it guessed where shaders keep their data, and the
wrong guesses fed the game's own programs bad data and hung the GPU. So I
wrote Echora's own translator in Rust, for four reasons:

- Shaders reach the game's real memory through a page table, the way the
  console's GPU sees it, instead of guesses.
- Every shader can be translated without running the game, so they can all
  be prepared before it starts. That step is not built yet.
- The PC's own hardware, such as the matrix units the game's upscaler needs,
  can be used directly instead of being emulated step by step.
- The whole project shares one language and one design.

It is a new design, with the details of each instruction checked against
public references and models of the hardware. It comes with a simulator that
runs a translated program on recorded inputs, which is how the translator's
output is checked against a reference without running the game.

The translator is general rather than specific to Ocarina of Time: it
handles the Switch 2's GPU instructions on their own terms, and it will move
to its own repository so other Switch 2 recompilation projects can use it.

That translator now handles every shader the game has used so far. The
first 3D scene came next: making each of the game's graphics calls do what
it does on the console. Most of the scene's faults turned out to be small
differences of that kind, such as how textures with several layers are laid
out in memory, which blend factors exist, or how a sampler compares depths.
Resolving texture handles stored in shader input buffers restored material
lighting on the Great Deku Tree.

The work has now moved on to speed. Much of the time went into waiting
rather than working: the CPU and GPU took turns instead of running side by
side, one lock serialised the game's threads, and the GPU stopped to drain
its work far more often than the game asked it to. Removing those waits
took the opening movie from about 28 to its full 60 pictures per second and
the first 3D scene from about 2 to about 14 frames per second. More recent
improvements to shader translation, texture uploads and CPU scheduling
brought that scene to about 20 frames per second.

Measurements then showed that most of a frame goes into the translated game
code itself, so the code generator is being redesigned. Instead of small
windows of code that keep the game's registers in memory and count every
block, each game function becomes one native function that keeps its
registers in local variables, and groups of floating-point operations run
natively, checked once through the CPU's own exception flags with an exact
fallback for the rare special values. On test kernels this runs about three
times faster; in the game it currently gives about 12%, because much of the
hot code still falls back to the older form. These options are opt-in until
they win clearly in the game ([lifter redesign](docs/lifter-redesign.md),
[code generation speed](docs/codegen-speed.md)).

Right now the focus is on accuracy and on getting into gameplay: making
water and fog match real-hardware footage of the same scenes, and fixing the
driver crash and the memory growth that stop runs past the opening scene.
The current comparisons match camera poses in the forest footage. A repeated
replay can change the water reflection even with the camera held still, so
water color comparisons use live frames. The memory trace now reports how
many bytes the renderer holds in targets, uploads and images awaiting release.
Tests check that finalized images stay alive until the GPU finishes and that
flushing an idle renderer releases them without submitting another batch.
Texture view registration validates and copies the view under the same lock.
Shader cache lookups compare the live guest bytes directly on AVX2 hosts
while retaining the byte-for-byte check.
The renderer also applies each fragment shader's declared color channels
alongside the guest's attachment write mask.
To trace the missing ground cover, the draw log records the first instance
and instance count of indexed instanced draws. A pixel watch can follow one
texel through a single frame while transferring only that texel to the CPU.
A matched capture of the fairy beside the wooden sign now shows the pale
core seen on console. A replay of its two shaders traced the earlier red
output to a vertex component the producer never wrote. In a separate forest
capture, both vegetation passes received 386 workgroups. A second live
capture checked the lists themselves. The depth and color passes received
the same 430 group IDs in the same order, covering 102,644 candidates.
A third capture read the visibility condition from the GPU and confirmed
the material pass was enabled. The marked slope still shows less leaf cover
than the console.
Speed work continues after that.

## Building

### Requirements

- Linux x86-64 with 4 KiB pages, PipeWire for host audio and a Wayland session for the launcher
- Your own dump of the game (update 1.1.1), as a NUP file or a folder
- A Vulkan GPU, about 16 GB of RAM and about 30 GB of free disk space
- On AMD GPUs, the Mesa RADV driver 26.1.4 or newer (older versions hang the
  GPU in 3D scenes, so Echora refuses to start on them)
- Rust 1.98 or newer for the full workspace (CI builds with 1.99.1), `git`, C and C++ compilers, NASM,
  `pkg-config` and these system libraries:

```sh
# Ubuntu
sudo apt install build-essential nasm pkg-config libclang-dev libpipewire-0.3-dev libudev-dev libxkbcommon-x11-dev libwayland-dev libfontconfig-dev libfreetype-dev libx11-xcb-dev libvulkan-dev
# Fedora
sudo dnf install gcc gcc-c++ nasm pkgconf-pkg-config clang-devel pipewire-devel systemd-devel libxkbcommon-x11-devel wayland-devel fontconfig-devel freetype-devel libxcb-devel vulkan-loader-devel
```

The C and C++ compilers build the native libraries, including libzstd and
the software sRGB ASTC decoder. NASM builds the AV1 decoder's assembly.

### Getting started

```sh
git clone https://github.com/Mars7x/echora.git
cd echora
cargo build --release
target/release/echora-launcher
```

Choose your game to install it. Echora translates and builds the whole
game on first use, which takes about an hour. It then opens the game.
Later starts go straight to the game. If an update requires another
build, progress appears automatically.

Use `echora-launcher --show` to open setup, change games or adjust
settings before you play. Select Play to close setup and start the game.

During play, press **Esc** or hold **+ and −** together on a controller
to open **System Options**. Use the arrows or D-pad to change settings,
then press Enter or A to save and resume. Esc or B discards edits.
The menu marks changes that take effect the next time the game starts.

For an optional way to optimize a prepared game on your machine, see
[profile-guided builds](docs/codegen-speed.md#profile-guided-host-builds).

See [Status](#status) for how far a run gets.

## Documentation

- [Architecture](docs/architecture.md): the crates and how they fit together
- [Development](docs/development.md): command-line tools and test runs
- [Setup and System Options](docs/design.md) covers Skaera, navigation and in-game settings
- [Content input](docs/content.md): NUP files and dumps
- [Roadmap](docs/roadmap.md): milestones and next steps
- [Research notes](docs/research.md): prior work Echora builds on
- [Testing](docs/testing.md): the test suites
- [Known limitations](docs/limitations.md): what does not work yet

## Legal

Echora is an independent project and is not affiliated with or endorsed by
Nintendo or NVIDIA. This repository contains only original source code, tests
and documentation. It does not include or download game files, keys or
firmware, so please do not open issues or pull requests that contain them or
code generated from them. Translated game code stays on your machine.

Echora is licensed under the GNU General Public License, version 3 or later.
See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
