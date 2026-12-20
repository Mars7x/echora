# Roadmap

Each phase counts as done only when the evidence named for it exists, not
when the code for it does.

| Phase | Done when | State |
|---|---|---|
| 0. Reuse audit | The reuse matrix and architecture decision are written ([research](research.md)). | Done 2026-11-06. |
| 1. Portable foundation | The workspace builds and its tests pass in CI on Linux and Windows. | Done 2026-11-06. |
| 2. Content processing | The NUP is validated and inventoried, and its ExeFS cached, without manual extraction; NUP and folder input give the same result. | Done for the supported input. Overlaying update RomFS on a base is not needed yet. |
| 3. Compiler foundation | Synthetic programs are translated and run natively with verified results, and missing blocks are reported. | Done 2026-11-06. The whole game (17.6 million discovered instructions) is translated and runs on Linux. |
| 4. Guest runtime | Translated startup reaches a recorded milestone. | Done 2026-11-06. Startup runs through boot, the system services and GPU setup to presented frames. |
| 5. Graphics and resolution | Synthetic workloads run at arbitrary sizes and resize safely. | In progress. NVN runs on Vulkan with Echora's own Rust shader translator, and the internal render scale is applied; the resolution planner is not connected yet. |
| 6. First game frame | A correct frame drawn by the game. | Done 2026-11-06 with the earlier C++ shader recompiler, and again on 2026-11-12 with Echora's own shader translator alone. |
| 7. Interactive gameplay | A playable scene with graphics, input and audio. | In progress. Manual Linux runs reach the forest after the opening and load an existing save to play into the village. The game's audio is mixed and played. See [known limitations](limitations.md). |
| 8. Native resolution | The internal render size is verified at several resolutions. | In progress. Full-opening runs have verified the guest's 1440p output and the 2160p preset. Some scene passes still use lower internal resolutions. |
| 9. Launcher | The launcher configures and starts Echora, and its settings work. | A prepared game opens directly. [Setup](design.md#setup) handles installation, preparation and preferences. [System Options](design.md#system-options-during-play) is available during play. |
| 10. Full-game compatibility | The game can be completed without known major failures. | Not started. |
| 11. High frame rates | Frame rates above 60 with no timing, physics or animation problems. | Not started. |
| 12. Performance | Reproducible measurements show gains without regressions. | In progress. The opening movie reaches 60 pictures per second (`ECHORA_MOVIE_RATE`). Sustained 60 FPS in gameplay remains open. See the [forest and village measurements](limitations.md#performance) and [replay comparisons](research.md#command-replay-on-the-saved-route). |
| 13. Other platforms | Real game code runs on another OS or CPU without rewriting the core. | Not started. |
| 14. Release quality | A clean build, setup and launch with user-supplied data. | Not started. |

## Next steps

1. Speed, until the first scene runs at the console's 60 frames per second
   (the opening movie already does): reduce the cost of translated code on
   the guest threads that drive simulation and record draws, and reduce
   the time per draw on the Vulkan replay thread.
2. Correct the water's colour and verify the remaining lighting in the first scene
   after the New Game movie. Then carry on to gameplay.
3. Sound: the remaining audio renderer effects (delay, biquad filter) and
   depop.
4. Measure the remaining opt-in code generation changes against game
   profiles. The default lift already uses inline vector arithmetic with
   whole-vector checks, branches that skip unused flags, and floating-point
   status kept in locals.
5. Shorten the first build from about an hour: leaner generated code (about
   a third smaller in tests so far), full optimisation only for the hot code a
   profile finds, and more parallel compiler jobs.
6. Reduce the memory used by ASTC textures on GPUs that need to decode them.
   Echora uploads compressed blocks when Vulkan supports the texture. The CPU
   fallback expands them to RGBA8, such as one 90-layer array after the
   opening movie that grows to 852 MiB. Re-encoding them as BC7, cached on disk
   like the shader binaries, would bring that close to the console's footprint.
7. Translate and compile every shader before the game starts, so nothing
   stutters while it runs. `echora shaders` already lists all 34,275 unique
   shader stages the game ships.
8. Check the opening movie's neural-network filter, which runs on the GPU's
   matrix units (cooperative matrices), against an exact emulation of the
   console's tensor cores.
