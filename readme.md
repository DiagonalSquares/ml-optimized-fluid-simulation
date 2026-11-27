# 2D fluid simulation

A Rust project for simulating two-dimensional fluid flow and testing ways to speed it up. The native app runs a deterministic all-pairs weakly compressible smoothed particle hydrodynamics (WCSPH) solver.

## Features

- **WCSPH reference solver.** Uses physical units, a Wendland C2 kernel, a Tait equation of state, and laminar viscosity. Supports rectangular domains with periodic axes or fixed no-slip walls.
- **Optimized CPU solver.** Use `simulation_project::optimized::Simulation` for the same WCSPH model with sorted cell keys and local neighbor lookup. Tests compare both solvers bit for bit. [NVIDIA uniform-grid method](https://developer.download.nvidia.com/assets/cuda/files/particles.pdf)
- **Adaptive integration and diagnostics.** Uses three-stage Runge-Kutta integration with adaptive timesteps and rollback on failure. Reports mass, momentum, kinetic energy, density range, and maximum Mach number.
- **Free-surface controls.** Exposes artificial viscosity, density diffusion, and a clamp for negative gauge pressure for experimental runs.
- **Desktop channel demo.** Displays laminar flow between stationary walls with periodic horizontal boundaries. Resizing changes the view.
- **Legacy SPH tools.** Retains the pixel-based solver, density visualization helpers, and compatibility imports. The [spatial grid visualizer](tools/grid_viz.html) shows sorted cell keys, start indexes, and neighboring cells in a browser.

## Current progress and next steps

The reference solver passes analytic shear-wave and channel-flow checks, conservation checks, and rollback tests. The CPU grid solver matches the reference in the parity tests. The coarse free-surface dam release still exceeds the density limit. The web directory contains a Vite scaffold. [Project file map](tools/project-file-map.svg)

1. Port cell-key generation, sorting, and cell ranges to the GPU. Verify numerical parity before using that backend for simulation.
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
| Run the legacy regression suite | `RAYON_NUM_THREADS=4 cargo test --locked --release --no-default-features --test accuracy` |
| Benchmark the legacy solver | `RAYON_NUM_THREADS=4 cargo bench --locked --no-default-features --bench simulation` |
| Open the grid visualizer on Linux | `xdg-open tools/grid_viz.html` |

Solver equations, detailed results, research sources, and archived verification are in the local `.codex/project-notes/README.md`.
