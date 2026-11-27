# 2D fluid simulation

A Rust project for simulating two-dimensional fluid flow and testing ways to speed it up. The native app runs a deterministic all-pairs weakly compressible smoothed particle hydrodynamics (WCSPH) solver.

## Features

- **WCSPH reference solver.** Uses physical units, a Wendland C2 kernel, a Tait equation of state, and laminar viscosity. Supports rectangular domains with periodic axes or fixed no-slip walls.
- **Optimized CPU solver.** Use `simulation_project::optimized::Simulation` for the same WCSPH model with sorted cell keys and local neighbor lookup. Tests compare both solvers bit for bit. [NVIDIA uniform-grid method](https://developer.download.nvidia.com/assets/cuda/files/particles.pdf)
- **WebGPU grid.** The browser module builds sorted cell keys and cell ranges with WGSL compute passes. It takes a GPU position buffer and keeps the results on the device for later compute or rendering passes. [Shader](web/src/gpu/grid.wgsl)
- **Live browser viewer.** Choose a periodic vortex, a walled channel, or one of two dam-break presets. Canvas 2D shows the moving particles, solid walls, and the gate before release. [Viewer entry point](web/index.html)
- **Adaptive integration and diagnostics.** Uses three-stage Runge-Kutta integration with adaptive timesteps and rollback on failure. Reports mass, momentum, kinetic energy, density range, and maximum Mach number.
- **Free-surface controls.** Exposes artificial viscosity, density diffusion, and a clamp for negative gauge pressure for experimental runs.
- **Desktop channel demo.** Displays laminar flow between stationary walls with periodic horizontal boundaries. Resizing changes the view.
- **Legacy SPH tools.** Retains the pixel-based solver, density visualization helpers, and compatibility imports. The [spatial grid visualizer](tools/grid_viz.html) shows sorted cell keys, start indexes, and neighboring cells in a browser.

## Current progress and next steps

The reference solver passes analytic shear-wave and channel-flow checks, conservation checks, and rollback tests. The CPU grid solver matches the reference in the parity tests. Browser checks compare the vortex, channel, and wide dam against Rust. The wide dam runs for 0.50 simulated seconds before wall impact. The short tank stops at the density limit. [Project file map](tools/project-file-map.svg)

1. Validate the browser solver beyond the periodic vortex, including solid-wall flows.
2. Validate a free-surface case against independent data before using it for machine learning.

## Commands

Run these commands from the repository root with Rust and Cargo installed. On Linux, the desktop app needs an X11 or XWayland session.

| Task | Command |
| --- | --- |
| Run the desktop demo | `cargo run --locked --release` |
| Run all tests | `cargo test --locked --release` |
| Run the headless test suite | `cargo test --locked --release --no-default-features` |
| Print physical verification results | `cargo test --locked --release --no-default-features --test physical_accuracy -- --nocapture` |
| Check optimized WCSPH parity | `cargo test --locked --release --no-default-features --test optimized_accuracy` |
| Compare WCSPH runtime and allocations | `cargo bench --locked --no-default-features --bench wcsph` |
| Count WCSPH interaction candidates | `cargo test --locked --release --no-default-features --lib candidate_work_matches_geometry_across_workloads -- --nocapture` |
| Install the web dependencies | `npm ci --prefix web` |
| Run the browser viewer and verification pages | `npm run dev --prefix web` |
| Build the viewer and reusable grid module | `npm run build --prefix web` |
| Preview the production build | `npm run preview --prefix web` |
| Run the legacy regression suite | `RAYON_NUM_THREADS=4 cargo test --locked --release --no-default-features --test accuracy` |
| Benchmark the legacy solver | `RAYON_NUM_THREADS=4 cargo bench --locked --no-default-features --bench simulation` |
| Open the grid visualizer on Linux | `xdg-open tools/grid_viz.html` |

Solver equations, detailed results, research sources, and archived verification are in the local `.codex/project-notes/README.md`.

## Watch the simulation

Open the root page at the local URL printed by Vite. Choose a preset from **Scenario**, then press **Play**. For the dam presets, Play removes the gate, and Reset puts it back. The vortex uses WebGPU when available. The walled presets run on the CPU. WebGPU requires localhost or HTTPS. The viewer starts paused if your browser requests reduced motion.

The production build is in `web/dist/`. The development server also has [grid checks](web/tests/grid.html) at `/tests/grid.html`, [vortex checks](web/tests/fluid.html) at `/tests/fluid.html`, and [wall scenario checks](web/tests/scenarios.html) at `/tests/scenarios.html`.

## Use the browser grid

Use `GpuGrid.create(device, { size, periodic, radius, particleCount })` with a WebGPU device. Pass a storage buffer of packed `vec2<f32>` positions to `grid.encode(encoder, positions)`. Read `sortedPairs` and `cellRanges` from subsequent GPU passes. The ranges use exclusive end indexes, and each cell takes eight bytes. Reuse the grid for a fixed particle count and call `grid.destroy()` when done.

The build also produces `web/dist/fluid-grid.js` for use in other browser code.
