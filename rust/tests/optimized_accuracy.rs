#[path = "support/wcsph_bits.rs"]
mod bits;

use bits::{assert_bits, assert_particles, assert_rates};
use simulation_project::optimized::Simulation as Optimized;
use simulation_project::wcsph::{Diagnostics, Domain, Parameters, Simulation as Reference};

fn diagnostics_bits(d: Diagnostics) -> [f64; 7] {
    [
        d.mass,
        d.momentum[0],
        d.momentum[1],
        d.kinetic_energy,
        d.density_range[0],
        d.density_range[1],
        d.max_mach,
    ]
}

fn assert_equivalent(optimized: &Optimized, reference: &Reference) {
    assert_particles(optimized.particles(), &reference.particles);
    assert_bits(&[optimized.time()], &[reference.time()]);
    assert_bits(
        &diagnostics_bits(optimized.diagnostics()),
        &diagnostics_bits(reference.diagnostics()),
    );
    match (optimized.rates(), reference.rates()) {
        (Ok(actual), Ok(expected)) => assert_rates(&actual, &expected),
        (Err(actual), Err(expected)) => assert_eq!(actual, expected),
        (_, _) => panic!("the reference and optimized solvers disagree on whether rates are valid"),
    }
}

#[test]
fn rates_and_trajectories_match_in_all_boundary_modes() {
    let mut parameters = Parameters::water(0.0625);
    parameters.viscosity = 0.003;
    parameters.gravity = [0.09, -0.14];
    for periodic in [[false, false], [true, false], [false, true], [true, true]] {
        parameters.free_surface = periodic != [false, false];
        let domain = Domain {
            size: [1.0, 0.75],
            periodic,
        };
        let positions = (0..192)
            .map(|i| (i * 43) % 192)
            .map(|i| {
                [
                    ((i % 16) as f64 + 0.5) * parameters.spacing,
                    ((i / 16) as f64 + 0.5) * parameters.spacing,
                ]
            })
            .collect::<Vec<_>>();
        let mut reference = Reference::new(parameters, domain, positions.clone()).unwrap();
        let mut optimized = Optimized::new(parameters, domain, positions).unwrap();
        for i in 0..192 {
            reference.particles.velocities[i] =
                [(i % 11) as f64 * 0.003 - 0.015, -((i % 5) as f64) * 0.003];
            reference.particles.densities[i] += (i % 13) as f64 * 0.15 - 0.9;
        }
        *optimized.particles_mut() = reference.particles.clone();
        assert_equivalent(&optimized, &reference);
        for duration in [0.0, 0.0031, 0.0073, 0.002, 0.015] {
            let steps = reference.advance(duration).unwrap();
            assert_eq!(optimized.advance(duration).unwrap(), steps);
            assert_equivalent(&optimized, &reference);
        }
    }
}

#[test]
fn grid_handles_support_edges_and_particles_crossing_periodic_seams() {
    let mut parameters = Parameters::water(0.0625);
    parameters.h = 0.125;
    parameters.gravity = [0.0; 2];
    let domain = Domain {
        size: [0.5625, 0.5625],
        periodic: [true; 2],
    };
    for separation in [0.25_f64.next_down(), 0.25, 0.25_f64.next_up()] {
        let positions = vec![[0.0, 0.0], [separation, 0.0], [0.56, 0.005], [0.1, 0.561]];
        let mut reference = Reference::new(parameters, domain, positions.clone()).unwrap();
        let mut optimized = Optimized::new(parameters, domain, positions).unwrap();
        reference.particles.densities[1] += 2.0;
        reference.particles.velocities[0] = [-0.08, -0.008];
        reference.particles.velocities[2] = [0.04, -0.03];
        *optimized.particles_mut() = reference.particles.clone();
        assert_equivalent(&optimized, &reference);
        assert_eq!(
            optimized.advance(0.001).unwrap(),
            reference.advance(0.001).unwrap()
        );
        assert!(reference.particles.positions[0][0] > 0.56);
        assert_equivalent(&optimized, &reference);
    }
}

#[test]
fn sparse_grids_match_across_cell_boundaries_and_periodic_images() {
    let mut parameters = Parameters::water(0.0625);
    parameters.h = 0.125;
    parameters.gravity = [0.0; 2];
    let domain = Domain {
        size: [625.0, 625.0],
        periodic: [true; 2],
    };
    let positions = vec![
        [0.006, 0.0],
        [624.92, 0.0],
        [0.239, 0.0],
        [0.253, 0.0],
        [400.0, 400.0],
        [400.21, 400.01],
        [400.3, 400.2],
    ];
    let mut reference = Reference::new(parameters, domain, positions.clone()).unwrap();
    let mut optimized = Optimized::new(parameters, domain, positions).unwrap();
    reference.particles.positions[2][0] -= domain.size[0];
    reference.particles.positions[5][1] += domain.size[1];
    reference.particles.densities[1] += 2.0;
    reference.particles.densities[3] += 1.0;
    reference.particles.velocities[5] = [0.03, 0.04];
    *optimized.particles_mut() = reference.particles.clone();
    assert_equivalent(&optimized, &reference);
    assert_eq!(
        optimized.advance(0.003).unwrap(),
        reference.advance(0.003).unwrap()
    );
    assert_equivalent(&optimized, &reference);
}

#[test]
fn empty_and_rejected_states_match_and_failed_advances_roll_back() {
    let parameters = Parameters::water(0.04);
    let domain = Domain {
        size: [1.2, 0.8],
        periodic: [false; 2],
    };
    let empty = Reference::new(parameters, domain, vec![]).unwrap();
    assert_equivalent(&Optimized::new(parameters, domain, vec![]).unwrap(), &empty);

    let periodic = Domain {
        periodic: [true, false],
        ..domain
    };
    let duplicates = vec![[0.0, 0.2], [1.2, 0.2]];
    assert_eq!(
        Optimized::new(parameters, periodic, duplicates.clone()).err(),
        Reference::new(parameters, periodic, duplicates).err()
    );

    let positions = (0..150)
        .map(|i| {
            [
                ((i % 15) as f64 + 0.5) * 0.04,
                ((i / 15) as f64 + 0.5) * 0.04,
            ]
        })
        .collect::<Vec<_>>();
    let mut reference = Reference::new(parameters, domain, positions.clone()).unwrap();
    let mut optimized = Optimized::new(parameters, domain, positions).unwrap();
    let initial = reference.particles.clone();
    let error = reference.advance(0.5).unwrap_err();
    assert!(error.contains("weak-compressibility limit"));
    assert_eq!(optimized.advance(0.5).unwrap_err(), error);
    assert_particles(optimized.particles(), &initial);
    assert_eq!(optimized.time().to_bits(), 0.0_f64.to_bits());
    assert_equivalent(&optimized, &reference);

    reference.particles.positions[100] = reference.particles.positions[2];
    *optimized.particles_mut() = reference.particles.clone();
    assert_equivalent(&optimized, &reference);
    assert_eq!(
        optimized.advance(0.001).unwrap_err(),
        reference.advance(0.001).unwrap_err()
    );

    reference.particles.predicted_positions.pop();
    *optimized.particles_mut() = reference.particles.clone();
    assert_equivalent(&optimized, &reference);
}

#[test]
fn exceptional_finite_inputs_preserve_reference_errors() {
    let mut parameters = Parameters::water(0.0625);
    parameters.free_surface = false;
    parameters.gravity = [0.0, -1e303];
    let domain = Domain {
        size: [1.0, 200.0],
        periodic: [true, false],
    };
    let positions = vec![[0.5, 0.04], [0.5, 199.5]];
    let reference = Reference::new(parameters, domain, positions.clone()).unwrap();
    assert!(reference.rates().is_err());
    assert_equivalent(
        &Optimized::new(parameters, domain, positions).unwrap(),
        &reference,
    );

    let periodic = Domain {
        periodic: [true; 2],
        ..domain
    };
    parameters.gravity = [0.0; 2];
    let positions = vec![[0.1, 0.1], [0.2, 0.1]];
    let mut reference = Reference::new(parameters, periodic, positions.clone()).unwrap();
    let mut optimized = Optimized::new(parameters, periodic, positions).unwrap();
    reference.particles.positions[0][0] = f64::MAX;
    reference.particles.positions[1][0] = -f64::MAX;
    *optimized.particles_mut() = reference.particles.clone();
    assert!(reference.rates().is_err());
    assert_equivalent(&optimized, &reference);
}
