# Unfinished performance experiments

Development stopped with these experiments still under evaluation.
The build ignores this directory. Each patch captures one independent
trial, including any diagnostic switches or tests it used. Some trials
overlap and some regressed performance. They do not establish a
60 FPS result.

Each patch was checked against its base revision and reproduced the
Rust source files from that trial. The archive excludes game data,
saves, generated game code, captures, machine-specific scripts and
build products.

| Base revision | Patches in `experiments/` |
| --- | --- |
| `d81bae3959d8cc9160b8a875a91366e76673afbd` | `comparison-loops.patch`, `compressed-texture-retention.patch`, `image-allocation-counters.patch` |
| `d8c343fe98c339228d85b50249c7767655cc7161` | All other patches |

To inspect a trial, save its patch outside the checkout first. In a
clean checkout of the indicated revision, use `git apply --check`
on the saved patch before applying it. Treat each trial separately.
