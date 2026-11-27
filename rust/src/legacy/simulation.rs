use super::physics::{
    apply_friction, apply_pressure_forces, predict_positions, resolve_collisions, update_positions,
};
use super::sph::precalculate_densities;
use crate::types::ParticleData;

pub fn simulation_step(
    particle_data: &mut ParticleData,
    smoothing_radius: f64,
    window_size: [f64; 2],
) {
    predict_positions(particle_data);
    precalculate_densities(particle_data, smoothing_radius);
    apply_pressure_forces(particle_data, smoothing_radius);
    apply_friction(&mut particle_data.velocities);
    resolve_collisions(particle_data, window_size);
    update_positions(particle_data);
}
