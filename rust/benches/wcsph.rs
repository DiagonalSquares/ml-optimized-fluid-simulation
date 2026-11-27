#[path = "support/allocations.rs"]
mod allocator;
#[path = "../tests/support/wcsph_bits.rs"]
mod bits;
#[path = "../tests/support/wcsph_workloads.rs"]
mod workloads;

use bits::{assert_bits, assert_particles, assert_rates};
use simulation_project::optimized::Simulation as Optimized;
use simulation_project::wcsph::{Domain, Parameters, Simulation as Reference};
use std::{hint::black_box, time::Instant};
use workloads::{Layout, SPACING, WORKLOADS, Workload};

const TRIALS: usize = 7;
const DURATION: f64 = 0.001;

struct Sample<T> {
    output: T,
    microseconds: f64,
    allocations: [usize; 2],
}

fn measure<T>(count_allocations: bool, run: impl FnOnce() -> T) -> Sample<T> {
    if count_allocations {
        let (output, allocations) = allocator::measure(|| black_box(run()));
        return Sample {
            output,
            microseconds: 0.0,
            allocations,
        };
    }
    let start = Instant::now();
    let output = black_box(run());
    Sample {
        output,
        microseconds: start.elapsed().as_secs_f64() * 1e6,
        allocations: [0; 2],
    }
}

fn compare<A, B>(
    workload: Workload,
    operation: &str,
    reference: impl Fn(bool) -> Sample<A>,
    optimized: impl Fn(bool) -> Sample<B>,
    check: impl Fn(&A, &B) -> usize,
) {
    check(&reference(false).output, &optimized(false).output);
    let mut reference_times = [0.0; TRIALS];
    let mut grid_times = [0.0; TRIALS];
    for trial in 0..TRIALS {
        let (old, new) = if trial % 2 == 0 {
            (reference(false), optimized(false))
        } else {
            let new = optimized(false);
            (reference(false), new)
        };
        check(&old.output, &new.output);
        reference_times[trial] = old.microseconds;
        grid_times[trial] = new.microseconds;
    }
    let old = reference(true);
    let new = optimized(true);
    let substeps = check(&old.output, &new.output);
    reference_times.sort_by(f64::total_cmp);
    grid_times.sort_by(f64::total_cmp);
    let [old_calls, old_bytes] = old.allocations;
    let [new_calls, new_bytes] = new.allocations;
    let old_median = reference_times[TRIALS / 2];
    let new_median = grid_times[TRIALS / 2];
    println!(
        "{},{},{operation},{substeps},{old_median:.3},{:.3},{:.3},{new_median:.3},{:.3},{:.3},{:.3},{old_calls},{new_calls},{old_bytes},{new_bytes}",
        workload.layout.name(),
        workload.count(),
        reference_times[0],
        reference_times[TRIALS - 1],
        grid_times[0],
        grid_times[TRIALS - 1],
        old_median / new_median,
    );
}

fn benchmark(workload: Workload) {
    let mut parameters = Parameters::water(SPACING);
    parameters.free_surface = false;
    parameters.gravity = [0.0; 2];
    if workload.layout == Layout::Channel {
        parameters.viscosity = 0.01;
        parameters.gravity = [0.02, 0.0];
        parameters.artificial_viscosity = 0.0;
        parameters.density_diffusion = 0.0;
    }
    let domain = Domain {
        size: workload.size(),
        periodic: workload.periodic(),
    };
    let positions = workload.positions();
    let mut reference = Reference::new(parameters, domain, positions.clone()).unwrap();
    let mut optimized = Optimized::new(parameters, domain, positions).unwrap();
    let particles = &mut reference.particles;
    for (i, (position, velocity)) in particles
        .positions
        .iter()
        .zip(&mut particles.velocities)
        .enumerate()
    {
        *velocity = match workload.layout {
            Layout::Channel => [
                parameters.gravity[0] / (2.0 * parameters.viscosity)
                    * position[1]
                    * (domain.size[1] - position[1]),
                0.0,
            ],
            Layout::Clustered => [0.04, -0.01],
            _ => [0.02 + (i % 11) as f64 * 0.001, -0.01],
        };
        if workload.layout == Layout::Periodic {
            particles.densities[i] += (i % 9) as f64 * 0.01 - 0.04;
        }
    }
    *optimized.particles_mut() = particles.clone();
    compare(
        workload,
        "rates",
        |allocations| measure(allocations, || black_box(&reference).rates().unwrap()),
        |allocations| measure(allocations, || black_box(&optimized).rates().unwrap()),
        |old, new| {
            assert_rates(new, old);
            0
        },
    );
    compare(
        workload,
        "advance",
        |allocations| {
            let mut run = reference.clone();
            measure(allocations, || {
                let substeps = run.advance(black_box(DURATION)).unwrap();
                (substeps, run)
            })
        },
        |allocations| {
            let mut run = optimized.clone();
            measure(allocations, || {
                let substeps = run.advance(black_box(DURATION)).unwrap();
                (substeps, run)
            })
        },
        |(old_steps, old), (new_steps, new)| {
            assert!(*old_steps > 0);
            assert_eq!(old_steps, new_steps);
            assert_bits(&[new.time()], &[DURATION]);
            assert_bits(&[new.time()], &[old.time()]);
            assert_particles(new.particles(), &old.particles);
            *old_steps
        },
    );
}

fn main() {
    assert!(!cfg!(debug_assertions), "run with cargo bench");
    allocator::check();
    eprintln!(
        "{TRIALS} measured trials per solver and operation. Advance duration is {DURATION} s."
    );
    println!(
        "layout,particles,operation,accepted_substeps,reference_median_us,reference_min_us,reference_max_us,grid_median_us,grid_min_us,grid_max_us,speedup,reference_allocation_calls,grid_allocation_calls,reference_requested_bytes,grid_requested_bytes"
    );
    for workload in WORKLOADS {
        benchmark(workload);
    }
}
