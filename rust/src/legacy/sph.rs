use rayon::prelude::*;
use std::f64::consts::PI;

use crate::types::ParticleData;

pub fn smoothing_kernel(radius: f64, distance: f64) -> f64 {
    if distance >= radius {
        return 0.0;
    }
    let normalized_radius = radius / 100.0;
    let normalized_distance = distance / 100.0;
    let volume = PI * normalized_radius.powf(4.0) / 6.0;
    let value = normalized_radius - normalized_distance;
    value * value / volume
}

pub fn smoothing_kernel_derivative(radius: f64, distance: f64) -> f64 {
    if distance >= radius {
        return 0.0;
    }
    let normalized_radius = radius / 100.0;
    let normalized_distance = distance / 100.0;
    let scale = 12.0 / (normalized_radius.powf(4.0) * PI);
    (normalized_distance - normalized_radius) * scale
}

pub fn calculate_density(particle_data: &ParticleData, index: usize, smoothing_radius: f64) -> f64 {
    let mut density = 0.0;
    let [reference_x, reference_y] = particle_data.predicted_positions[index];

    for &[x, y] in &particle_data.predicted_positions {
        let dx = reference_x - x;
        let dy = reference_y - y;
        let distance = (dx * dx + dy * dy).sqrt();
        let influence = smoothing_kernel(smoothing_radius, distance);
        density += particle_data.mass * influence;
    }
    density
}

pub fn precalculate_densities(particle_data: &mut ParticleData, smoothing_radius: f64) {
    let densities: Vec<f64> = (0..particle_data.densities.len())
        .into_par_iter()
        .map(|i| calculate_density(particle_data, i, smoothing_radius))
        .collect();

    particle_data.densities = densities;
}

pub fn approximate_value(
    point: &[f64; 2],
    particle_data: &ParticleData,
    smoothing_radius: f64,
) -> f64 {
    let mut value = 0.0;
    let mass = particle_data.mass;
    let radius_sq = smoothing_radius * smoothing_radius;

    for (i, &[x, y]) in particle_data.positions.iter().enumerate() {
        let dx = point[0] - x;
        let dy = point[1] - y;
        let distance_sq = dx * dx + dy * dy;

        if distance_sq > radius_sq {
            continue;
        }

        let distance = distance_sq.sqrt();
        let influence = smoothing_kernel(smoothing_radius, distance);
        value += example_function(x, y) * influence * mass / particle_data.densities[i];
    }

    value
}

#[allow(dead_code)]
pub fn example_function(x: f64, y: f64) -> f64 {
    (((y / 50.0) + (x / 50.0).sin()).cos() + 1.0) / 2.0
}
