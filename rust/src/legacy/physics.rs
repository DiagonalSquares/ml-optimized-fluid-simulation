use rayon::prelude::*;

use super::sph::smoothing_kernel_derivative;
use crate::types::ParticleData;

const FRICTION: f64 = 0.99;
#[allow(dead_code)]
const GRAVITY: [f64; 2] = [0.0, 0.098];
const TARGET_DENSITY: f64 = 2.0;
const PRESSURE_MULTIPLIER: f64 = 0.5;

pub fn set_positions(positions: &mut Vec<[f64; 2]>, window_size: [f64; 2], randomize: bool) {
    if randomize {
        use rand::Rng;
        let mut rng = rand::rng();
        for position in positions.iter_mut() {
            position[0] = rng.random_range(0.0..window_size[0]);
            position[1] = rng.random_range(0.0..window_size[1]);
        }
    } else {
        let grid_size = positions.len().isqrt();
        let spacing_x = window_size[0] / 2.0 / (grid_size + 1) as f64;
        let spacing_y = window_size[1] / 2.0 / (grid_size + 1) as f64;

        for i in 0..grid_size {
            for j in 0..grid_size {
                let x = spacing_x * (i as f64 + 1.0);
                let y = spacing_y * (j as f64 + 1.0);
                positions[i * grid_size + j] = [x, y];
            }
        }
    }
}

pub fn apply_gravity(velocities: &mut Vec<[f64; 2]>) {
    for velocity in velocities {
        velocity[0] += GRAVITY[0];
        velocity[1] += GRAVITY[1];
    }
}

pub fn apply_friction(velocities: &mut Vec<[f64; 2]>) {
    for velocity in velocities {
        velocity[0] *= FRICTION;
        velocity[1] *= FRICTION;
    }
}

pub fn resolve_collisions(particle_data: &mut ParticleData, window_size: [f64; 2]) {
    for (index, &[x, y]) in particle_data.positions.iter().enumerate() {
        let velocity = &mut particle_data.velocities[index];

        if x <= 0.0 || x >= window_size[0] {
            velocity[0] = -velocity[0];
        }
        if y <= 0.0 || y >= window_size[1] {
            velocity[1] = -velocity[1];
        }
    }
}

pub fn update_positions(particle_data: &mut ParticleData) {
    for (index, position) in particle_data.positions.iter_mut().enumerate() {
        let [vx, vy] = particle_data.velocities[index];
        position[0] += vx;
        position[1] += vy;
    }
}

pub fn calculate_pressure_force(
    particle_data: &ParticleData,
    index: usize,
    smoothing_radius: f64,
) -> [f64; 2] {
    let mut net_force = [0.0, 0.0];
    let [reference_x, reference_y] = particle_data.positions[index];

    for (i, &[x, y]) in particle_data.positions.iter().enumerate() {
        if i == index {
            continue;
        }

        let dx = reference_x - x;
        let dx_squared = dx.powf(2.0);
        let dy = reference_y - y;
        let distance = (dx_squared + dy.powf(2.0)).sqrt();

        if distance == 0.0 {
            continue;
        }

        let direction = [dx / distance, dy / distance];

        let slope = smoothing_kernel_derivative(smoothing_radius, distance);
        let density = particle_data.densities[i];

        if density == 0.0 {
            continue;
        }

        let shared_pressure = calculate_shared_pressure(particle_data.densities[index], density);
        net_force[0] += -shared_pressure * direction[0] * slope * particle_data.mass / density;
        net_force[1] += -shared_pressure * direction[1] * slope * particle_data.mass / density;
    }

    net_force
}

pub fn apply_pressure_forces(particle_data: &mut ParticleData, smoothing_radius: f64) {
    let pressure_forces: Vec<_> = (0..particle_data.positions.len())
        .into_par_iter()
        .map(|i| calculate_pressure_force(particle_data, i, smoothing_radius))
        .collect();

    for (i, velocity) in particle_data.velocities.iter_mut().enumerate() {
        let density = particle_data.densities[i];
        if density > 0.0 {
            let [force_x, force_y] = pressure_forces[i];
            velocity[0] += force_x / density / particle_data.mass;
            velocity[1] += force_y / density / particle_data.mass;
        }
    }
}

pub fn calculate_shared_pressure(density_a: f64, density_b: f64) -> f64 {
    let pressure_a = convert_density_to_pressure(density_a);
    let pressure_b = convert_density_to_pressure(density_b);
    (pressure_a + pressure_b) / 2.0
}

pub fn convert_density_to_pressure(density: f64) -> f64 {
    let density_error = density - TARGET_DENSITY;
    density_error * PRESSURE_MULTIPLIER
}

pub fn predict_positions(particle_data: &mut ParticleData) {
    for (index, &[x, y]) in particle_data.positions.iter().enumerate() {
        let [vx, vy] = particle_data.velocities[index];
        particle_data.predicted_positions[index][0] = x + vx;
        particle_data.predicted_positions[index][1] = y + vy;
    }
}
