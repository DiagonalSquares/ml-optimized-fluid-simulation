use super::grid::Grid;
use super::{Domain, Parameters, ParticleData, Rates, Simulation, kernel, kernel_derivative};

pub(super) fn positions(p: Parameters, domain: Domain) -> Result<Vec<[f64; 2]>, String> {
    if domain.periodic == [true; 2] {
        return Ok(vec![]);
    }
    let layers = (2.0 * p.h / p.spacing).ceil() as i32;
    let nx = (domain.size[0] / p.spacing).round() as i32;
    let ny = (domain.size[1] / p.spacing).round() as i32;
    let padding = [
        if domain.periodic[0] { 0 } else { layers },
        if domain.periodic[1] { 0 } else { layers },
    ];
    let count =
        (nx + 2 * padding[0]) as usize * (ny + 2 * padding[1]) as usize - nx as usize * ny as usize;
    if count > 1_000_000 {
        return Err(
            "reference wall-particle budget exceeded; reduce support or domain resolution".into(),
        );
    }
    let mut walls = Vec::with_capacity(count);
    for x in -padding[0]..nx + padding[0] {
        for y in -padding[1]..ny + padding[1] {
            if x < 0 || y < 0 || x >= nx || y >= ny {
                walls.push([(x as f64 + 0.5) * p.spacing, (y as f64 + 0.5) * p.spacing]);
            }
        }
    }
    Ok(walls)
}

impl Simulation {
    pub(super) fn wall_forces(
        &self,
        data: &ParticleData,
        pressure: &[f64],
        rates: &mut Rates,
        grid: Option<&Grid>,
    ) {
        if self.walls.is_empty() {
            return;
        }
        let grid = grid.filter(|_| self.can_skip_zero_weight(data, pressure));
        let mut neighbors = Vec::new();
        for &wall in &self.walls {
            if let Some(grid) = grid {
                grid.collect_neighbors(wall, &mut neighbors);
                self.apply_wall(
                    wall,
                    data,
                    pressure,
                    rates,
                    neighbors.iter().map(|&id| id as usize),
                );
            } else {
                self.apply_wall(wall, data, pressure, rates, 0..data.positions.len());
            }
        }
    }

    fn can_skip_zero_weight(&self, data: &ParticleData, pressure: &[f64]) -> bool {
        let [width, height] = self.domain.size;
        let [gx, gy] = self.parameters.gravity;
        let hydrostatic_bound = 2.0 * width * gx.abs() + 2.0 * height * gy.abs();
        let max_density = data.densities.iter().copied().fold(0.0, f64::max);
        let max_pressure = pressure.iter().map(|p| p.abs()).fold(0.0, f64::max);
        (max_pressure + max_density * hydrostatic_bound).is_finite()
    }

    fn apply_wall(
        &self,
        wall: [f64; 2],
        data: &ParticleData,
        pressure: &[f64],
        rates: &mut Rates,
        candidates: impl Iterator<Item = usize> + Clone,
    ) {
        let p = self.parameters;
        let mut weight = 0.0;
        let mut wall_pressure = 0.0;
        let mut ghost_velocity = [0.0; 2];
        for i in candidates.clone() {
            let r = self.domain.separation(wall, data.positions[i]);
            let w = kernel(p.h, r[0].hypot(r[1]));
            weight += w;
            wall_pressure +=
                (pressure[i] + data.densities[i] * (p.gravity[0] * r[0] + p.gravity[1] * r[1])) * w;
            for (axis, v) in ghost_velocity.iter_mut().enumerate() {
                *v -= data.velocities[i][axis] * w;
            }
        }
        if weight == 0.0 {
            return;
        }
        wall_pressure /= weight;
        if p.free_surface {
            wall_pressure = wall_pressure.max(0.0);
        }
        let wall_density = p.density_from_pressure(wall_pressure);
        for v in &mut ghost_velocity {
            *v /= weight;
        }
        for i in candidates {
            let r = self.domain.separation(data.positions[i], wall);
            let distance = r[0].hypot(r[1]);
            if distance == 0.0 || distance >= 2.0 * p.h {
                continue;
            }
            let density = data.densities[i];
            let velocity = data.velocities[i];
            let grad = kernel_derivative(p.h, distance) / distance;
            let pressure_factor = -data.mass
                * (pressure[i] / density.powi(2)
                    + wall_pressure / wall_density.powi(2)
                    + self.artificial_pressure(density, wall_density, r, velocity))
                * grad;
            let viscous_factor =
                self.viscous_factor(data.mass, density, wall_density, distance, grad);
            let relative_velocity = [
                velocity[0] - ghost_velocity[0],
                velocity[1] - ghost_velocity[1],
            ];
            // Adami's solid continuity uses the extrapolated no-slip ghost velocity.
            rates.density_rate[i] += density / wall_density
                * data.mass
                * grad
                * (relative_velocity[0] * r[0] + relative_velocity[1] * r[1]);
            for axis in 0..2 {
                rates.acceleration[i][axis] +=
                    pressure_factor * r[axis] + viscous_factor * relative_velocity[axis];
            }
        }
    }
}
