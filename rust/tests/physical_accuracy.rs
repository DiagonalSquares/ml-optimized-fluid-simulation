use simulation_project::wcsph::{Domain, Parameters, Simulation, kernel, kernel_derivative};
use std::f64::consts::PI;

fn periodic(n: usize, viscosity: f64, max_dt: f64) -> Simulation {
    let mut p = Parameters::water(1.0 / n as f64);
    p.sound_speed = 2.0;
    p.viscosity = viscosity;
    p.artificial_viscosity = 0.0;
    p.density_diffusion = 0.0;
    p.gravity = [0.0; 2];
    p.max_dt = max_dt;
    p.free_surface = false;
    Simulation::new(
        p,
        Domain {
            size: [1.0; 2],
            periodic: [true; 2],
        },
        (0..n * n)
            .map(|i| {
                [
                    ((i % n) as f64 + 0.5) / n as f64,
                    ((i / n) as f64 + 0.5) / n as f64,
                ]
            })
            .collect(),
    )
    .unwrap()
}

#[test]
fn kernel_is_normalized_and_gradient_matches_finite_difference() {
    for h in [0.01, 0.5, 2.0] {
        let dr = 2.0 * h / 20000.0;
        let integral: f64 = (0..20000)
            .map(|i| {
                let r = (i as f64 + 0.5) * dr;
                2.0 * PI * r * kernel(h, r) * dr
            })
            .sum();
        assert!((integral - 1.0).abs() < 1e-8, "integral={integral}");
        for q in [0.1, 0.5, 1.0, 1.9] {
            let r = q * h;
            let eps = 1e-5 * h;
            let numerical = (kernel(h, r + eps) - kernel(h, r - eps)) / (2.0 * eps);
            assert!((numerical - kernel_derivative(h, r)).abs() < 1e-7 / h.powi(3));
        }
        assert_eq!(kernel(h, 2.0 * h), 0.0);
        assert_eq!(kernel_derivative(h, 0.0), 0.0);
    }
}

#[test]
fn tait_equation_has_the_prescribed_sound_speed() {
    let p = Parameters::water(0.02);
    for rho in [990.0, 1000.0, 1010.0] {
        let eps = 1e-3;
        let derivative = (p.pressure(rho + eps) - p.pressure(rho - eps)) / (2.0 * eps);
        assert!((derivative / p.local_sound_speed(rho).powi(2) - 1.0).abs() < 1e-8);
        assert!((p.density_from_pressure(p.pressure(rho)) / rho - 1.0).abs() < 1e-14);
    }
}

#[test]
fn uniform_periodic_translation_has_no_drag_or_density_drift() {
    let mut s = periodic(8, 0.01, 0.002);
    s.particles.velocities.fill([0.1, -0.2]);
    let initial = s.particles.positions.clone();
    s.advance(0.1).unwrap();
    for (i, x) in s.particles.positions.iter().enumerate() {
        for axis in 0..2 {
            let expected = (initial[i][axis] + [0.01, -0.02][axis]).rem_euclid(1.0);
            assert!((x[axis] - expected).abs() < 1e-12);
        }
        assert!((s.particles.densities[i] - 1000.0).abs() < 1e-9);
    }
}

fn shear_error(n: usize, max_dt: f64) -> f64 {
    let nu = 0.05;
    let mut s = periodic(n, nu, max_dt);
    for (x, v) in s
        .particles
        .positions
        .iter()
        .zip(&mut s.particles.velocities)
    {
        v[0] = 0.01 * (2.0 * PI * x[1]).sin();
    }
    s.advance(0.1).unwrap();
    let amplitude = 0.01 * (-nu * (2.0 * PI).powi(2) * 0.1).exp();
    let error = s
        .particles
        .positions
        .iter()
        .zip(&s.particles.velocities)
        .map(|(x, v)| (v[0] - amplitude * (2.0 * PI * x[1]).sin()).powi(2))
        .sum::<f64>();
    (error / s.particles.positions.len() as f64).sqrt() / amplitude
}

#[test]
fn viscous_shear_wave_matches_analytic_decay_and_improves_with_resolution() {
    let coarse = shear_error(12, 0.001);
    let fine = shear_error(24, 0.001);
    println!("shear relative RMS: n12={coarse:e}, n24={fine:e}");
    assert!(fine < coarse, "{coarse} -> {fine}");
    assert!(fine < 0.03, "relative RMS={fine}");
}

#[test]
fn invalid_input_is_rejected_without_advancing() {
    let mut s = periodic(8, 0.0, 0.001);
    let positions = s.particles.positions.clone();
    assert!(s.advance(f64::NAN).is_err());
    assert!(s.advance(-1.0).is_err());
    assert_eq!(s.particles.positions, positions);
    assert_eq!(s.time(), 0.0);
}

#[test]
fn symmetric_pressure_conserves_linear_and_angular_momentum() {
    let mut p = Parameters::water(0.05);
    p.gravity = [0.0; 2];
    p.viscosity = 0.0;
    p.free_surface = false;
    let mut s = Simulation::new(
        p,
        Domain {
            size: [1.0; 2],
            periodic: [false; 2],
        },
        vec![[0.45, 0.45], [0.5, 0.5], [0.55, 0.45]],
    )
    .unwrap();
    s.particles.densities = vec![1001.0, 1002.0, 1003.0];
    let rates = s.rates().unwrap();
    let mut total = [0.0; 2];
    let mut torque = 0.0;
    for (x, a) in s.particles.positions.iter().zip(&rates.acceleration) {
        for axis in 0..2 {
            total[axis] += s.particles.mass * a[axis];
        }
        torque += s.particles.mass * (x[0] * a[1] - x[1] * a[0]);
    }
    assert!(total[0].abs() < 1e-10 && total[1].abs() < 1e-10);
    assert!(torque.abs() < 1e-10);
}

#[test]
fn viscosity_dissipates_energy_without_destroying_momentum() {
    let mut s = periodic(12, 0.05, 0.001);
    for (i, v) in s.particles.velocities.iter_mut().enumerate() {
        *v = [(i % 3) as f64 * 0.001, (i % 7) as f64 * 0.001];
    }
    let before = s.diagnostics();
    s.advance(0.01).unwrap();
    let after = s.diagnostics();
    assert!(after.kinetic_energy < before.kinetic_energy);
    for axis in 0..2 {
        assert!((after.momentum[axis] - before.momentum[axis]).abs() < 1e-11);
    }
    assert_eq!(after.mass, before.mass);
}

fn acoustic_energy(s: &Simulation) -> f64 {
    let p = s.parameters();
    s.particles
        .densities
        .iter()
        .zip(&s.particles.velocities)
        .map(|(rho, v)| {
            0.5 * s.particles.mass
                * (v[0] * v[0]
                    + v[1] * v[1]
                    + p.sound_speed.powi(2) * (rho / p.rest_density - 1.0).powi(2))
        })
        .sum()
}

#[test]
fn inviscid_acoustic_wave_remains_bounded_for_multiple_periods() {
    let mut s = periodic(12, 0.0, 0.004);
    for (x, v) in s
        .particles
        .positions
        .iter()
        .zip(&mut s.particles.velocities)
    {
        v[0] = 0.0002 * (2.0 * PI * x[0]).sin();
    }
    let initial = acoustic_energy(&s);
    for _ in 0..20 {
        s.advance(0.05).unwrap();
        let ratio = acoustic_energy(&s) / initial;
        assert!(
            (0.98..1.02).contains(&ratio),
            "acoustic energy ratio={ratio}"
        );
    }
}

fn acoustic_solution(dt: f64) -> Vec<f64> {
    let mut s = periodic(8, 0.0, dt);
    for (x, v) in s
        .particles
        .positions
        .iter()
        .zip(&mut s.particles.velocities)
    {
        v[0] = 0.001 * (2.0 * PI * x[0]).sin();
    }
    s.advance(0.08).unwrap();
    s.particles.velocities.iter().map(|v| v[0]).collect()
}

#[test]
fn time_refinement_reduces_error_at_fixed_spatial_resolution() {
    let reference = acoustic_solution(0.00025);
    let error = |dt| {
        acoustic_solution(dt)
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let errors = [error(0.004), error(0.002), error(0.001)];
    println!("time refinement L2: {errors:?}");
    assert!(errors[1] < errors[0] / 4.0 && errors[2] < errors[1] / 4.0);
}

fn channel(n: usize) -> Simulation {
    let dx = 1.0 / n as f64;
    let mut p = Parameters::water(dx);
    p.sound_speed = 10.0;
    p.gravity = [0.0; 2];
    p.viscosity = 0.1;
    p.artificial_viscosity = 0.0;
    p.density_diffusion = 0.0;
    p.free_surface = false;
    p.max_dt = 0.002;
    Simulation::new(
        p,
        Domain {
            size: [0.5, 1.0],
            periodic: [true, false],
        },
        (0..n * n / 2)
            .map(|i| {
                [
                    ((i % (n / 2)) as f64 + 0.5) * dx,
                    ((i / (n / 2)) as f64 + 0.5) * dx,
                ]
            })
            .collect(),
    )
    .unwrap()
}

fn poiseuille_error(n: usize) -> f64 {
    let mut s = channel(n);
    let mut p = s.parameters();
    p.gravity = [0.01, 0.0];
    s = Simulation::new(p, s.domain(), s.particles.positions).unwrap();
    for (x, v) in s
        .particles
        .positions
        .iter()
        .zip(&mut s.particles.velocities)
    {
        v[0] = 0.01 / (2.0 * p.viscosity) * x[1] * (1.0 - x[1]);
    }
    s.advance(0.1).unwrap();
    let mut e = 0.0;
    let mut norm = 0.0;
    for (x, v) in s.particles.positions.iter().zip(&s.particles.velocities) {
        let expected = 0.01 / (2.0 * p.viscosity) * x[1] * (1.0 - x[1]);
        e += (v[0] - expected).powi(2);
        norm += expected.powi(2);
    }
    (e / norm).sqrt()
}

#[test]
fn no_slip_poiseuille_channel_preserves_parabolic_profile_under_refinement() {
    let coarse = poiseuille_error(16);
    let fine = poiseuille_error(32);
    println!("Poiseuille relative L2: n16={coarse:e}, n32={fine:e}");
    assert!(fine < coarse && fine < 0.05);
}

#[test]
fn channel_flow_develops_from_rest_like_the_analytic_transient() {
    let mut errors = vec![];
    for n in [16, 32] {
        let initial = channel(n);
        let mut p = initial.parameters();
        p.gravity = [0.01, 0.0];
        let mut s = Simulation::new(p, initial.domain(), initial.particles.positions).unwrap();
        let time = 0.3;
        s.advance(time).unwrap();
        let mut squared_error = 0.0;
        let mut norm = 0.0;
        for (x, v) in s.particles.positions.iter().zip(&s.particles.velocities) {
            let y = x[1];
            let transient = (1..100)
                .step_by(2)
                .map(|m| {
                    let k = m as f64 * PI;
                    4.0 * 0.01 / (p.viscosity * k.powi(3))
                        * (k * y).sin()
                        * (-p.viscosity * k * k * time).exp()
                })
                .sum::<f64>();
            let expected = 0.01 / (2.0 * p.viscosity) * y * (1.0 - y) - transient;
            squared_error += (v[0] - expected).powi(2);
            norm += expected.powi(2);
        }
        errors.push((squared_error / norm).sqrt());
    }
    println!("rest-start transient Poiseuille relative L2: {errors:?}");
    assert!(errors[1] < errors[0] && errors[1] < 0.03);
}

#[test]
fn barotropic_hydrostatic_tank_stays_near_equilibrium() {
    let mut s = channel(24);
    let mut p = s.parameters();
    p.gravity = [0.0, -1.0];
    p.sound_speed = 20.0;
    s = Simulation::new(p, s.domain(), s.particles.positions).unwrap();
    // Exact hydrostatic solution of this barotropic EOS with zero gauge pressure at y=1.
    for (x, rho) in s.particles.positions.iter().zip(&mut s.particles.densities) {
        *rho = p.rest_density * (1.0 + 6.0 * (1.0 - x[1]) / p.sound_speed.powi(2)).powf(1.0 / 6.0);
    }
    let original = s.particles.positions.clone();
    s.advance(0.1).unwrap();
    let max_speed = s
        .particles
        .velocities
        .iter()
        .map(|v| v[0].hypot(v[1]))
        .fold(0.0, f64::max);
    let displacement = s
        .particles
        .positions
        .iter()
        .zip(original)
        .map(|(a, b)| (a[1] - b[1]).abs())
        .fold(0.0, f64::max);
    println!("hydrostatic max speed={max_speed:e}, displacement={displacement:e}");
    assert!(max_speed < 0.02 && displacement < 0.005);
}

#[test]
fn isolated_particle_follows_ballistic_motion_without_artificial_drag() {
    let mut p = Parameters::water(0.05);
    p.gravity = [0.0, -1.0];
    let mut s = Simulation::new(
        p,
        Domain {
            size: [1.0; 2],
            periodic: [false; 2],
        },
        vec![[0.5, 0.5]],
    )
    .unwrap();
    s.particles.velocities[0] = [0.1, 0.0];
    s.advance(0.05).unwrap();
    assert!((s.particles.positions[0][0] - 0.505).abs() < 1e-12);
    assert!((s.particles.positions[0][1] - (0.5 - 0.5 * 0.05 * 0.05)).abs() < 1e-12);
    assert!((s.particles.velocities[0][1] + 0.05).abs() < 1e-12);
}

#[test]
fn empty_domain_and_invalid_parameters_are_handled() {
    let mut p = Parameters::water(0.05);
    let domain = Domain {
        size: [1.0; 2],
        periodic: [true; 2],
    };
    let mut empty = Simulation::new(p, domain, vec![]).unwrap();
    empty.advance(0.01).unwrap();
    assert_eq!(empty.diagnostics().mass, 0.0);
    p.sound_speed = f64::NAN;
    assert!(Simulation::new(p, domain, vec![]).is_err());
    p = Parameters::water(0.05);
    p.viscosity = -1.0;
    assert!(Simulation::new(p, domain, vec![]).is_err());
    p = Parameters::water(0.05);
    assert!(Simulation::new(p, domain, vec![[f64::NAN, 0.5]]).is_err());
}

#[test]
fn underresolved_free_surface_is_rejected_instead_of_returning_nonphysical_water() {
    let p = Parameters::water(0.04);
    let positions = (0..150)
        .map(|i| {
            [
                ((i % 15) as f64 + 0.5) * p.spacing,
                ((i / 15) as f64 + 0.5) * p.spacing,
            ]
        })
        .collect();
    let mut s = Simulation::new(
        p,
        Domain {
            size: [1.2, 0.8],
            periodic: [false; 2],
        },
        positions,
    )
    .unwrap();
    let original = s.particles.clone();
    let error = s.advance(0.5).unwrap_err();
    assert!(error.contains("weak-compressibility limit"), "{error}");
    assert_eq!(s.particles, original);
    assert_eq!(s.time(), 0.0);
}

#[test]
fn failure_during_integration_rolls_back_all_state() {
    let p = Parameters::water(0.05);
    let mut s = Simulation::new(
        p,
        Domain {
            size: [1.0; 2],
            periodic: [false; 2],
        },
        vec![[0.999, 0.5]],
    )
    .unwrap();
    s.particles.velocities[0] = [100.0, 0.0];
    let original = s.particles.clone();
    assert!(s.advance(0.1).is_err());
    assert_eq!(s.particles, original);
    assert_eq!(s.time(), 0.0);
}

#[test]
fn malformed_states_and_unsupported_geometry_are_rejected() {
    let mut p = Parameters::water(0.05);
    let box_domain = Domain {
        size: [1.0; 2],
        periodic: [false; 2],
    };
    for h in [1.0, 1000.0, f64::MAX] {
        p.h = h;
        assert!(Simulation::new(p, box_domain, vec![]).is_err());
    }
    p = Parameters::water(0.05);
    assert!(Simulation::new(p, box_domain, vec![[0.5, 0.5]; 2]).is_err());
    let mut huge_support = Parameters::water(0.0001);
    huge_support.h = 0.49;
    assert!(
        Simulation::new(huge_support, box_domain, vec![])
            .err()
            .unwrap()
            .contains("budget")
    );
    assert!(
        Simulation::new(
            p,
            Domain {
                size: [1.01, 1.0],
                ..box_domain
            },
            vec![]
        )
        .is_err()
    );
    let mut s = periodic(8, 0.0, 0.001);
    s.particles.velocities.pop();
    assert!(s.rates().is_err());
    let mut s = periodic(8, 0.0, 0.001);
    s.particles.densities[0] = 0.0;
    assert!(s.rates().is_err());
    let mut s = periodic(8, 0.0, 0.001);
    s.particles.mass *= 2.0;
    assert!(s.advance(0.01).is_err());
    let mut s = periodic(8, 0.0, 0.001);
    s.particles.positions[1] = s.particles.positions[0];
    assert!(s.rates().is_err());
}

#[test]
fn periodic_initial_positions_are_wrapped_consistently() {
    let p = Parameters::water(0.05);
    let s = Simulation::new(
        p,
        Domain {
            size: [1.0; 2],
            periodic: [true; 2],
        },
        vec![[1.25, -0.25]],
    )
    .unwrap();
    assert_eq!(s.particles.positions[0], [0.25, 0.75]);
    assert_eq!(s.particles.predicted_positions, s.particles.positions);
}

#[test]
fn numerical_stabilizers_have_their_documented_signs() {
    let mut p = Parameters::water(0.05);
    p.gravity = [0.0; 2];
    p.viscosity = 0.0;
    p.free_surface = false;
    let domain = Domain {
        size: [1.0; 2],
        periodic: [false; 2],
    };
    let mut s = Simulation::new(p, domain, vec![[0.45, 0.5], [0.55, 0.5]]).unwrap();
    s.particles.velocities = vec![[0.01, 0.0], [-0.01, 0.0]];
    let approaching = s.rates().unwrap();
    assert!(approaching.acceleration[0][0] < 0.0);
    assert_eq!(
        approaching.acceleration[0][0],
        -approaching.acceleration[1][0]
    );
    s.particles.velocities = vec![[-0.01, 0.0], [0.01, 0.0]];
    assert_eq!(s.rates().unwrap().acceleration, vec![[0.0; 2]; 2]);
    s.particles.velocities.fill([0.0; 2]);
    s.particles.densities = vec![1001.0, 999.0];
    let diffusion = s.rates().unwrap();
    assert!(diffusion.density_rate[0] < 0.0 && diffusion.density_rate[1] > 0.0);
}

#[test]
fn closed_walls_preserve_uniform_negative_gauge_pressure() {
    let base = channel(16);
    let p = base.parameters();
    let mut s = Simulation::new(p, base.domain(), base.particles.positions).unwrap();
    s.particles.densities.fill(999.0);
    let max_accel = s
        .rates()
        .unwrap()
        .acceleration
        .iter()
        .flatten()
        .map(|a| a.abs())
        .fold(0.0, f64::max);
    assert!(
        max_accel < 1e-10,
        "spurious uniform-pressure acceleration={max_accel}"
    );
}
