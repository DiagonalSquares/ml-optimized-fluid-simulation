//! Deterministic all-pairs WCSPH in metres, seconds and kilograms per unit depth.
//! See the repository readme for equations, validation evidence and remaining limits.
mod grid;
mod integration;
mod kernel;
mod walls;
use crate::types::ParticleData;
pub(crate) use grid::NeighborSearch;
use grid::visit_pairs;
pub use kernel::{kernel, kernel_derivative};

#[derive(Clone, Copy, Debug)]
pub struct Parameters {
    pub spacing: f64,
    pub h: f64,
    pub rest_density: f64,
    /// Artificial acoustic speed; choose well above the expected fluid speed.
    pub sound_speed: f64,
    /// Physical kinematic viscosity in m²/s; no frame-dependent friction.
    pub viscosity: f64,
    /// Monaghan compression-only acoustic stabilization; set zero for inviscid verification.
    pub artificial_viscosity: f64,
    /// Delta-SPH density-noise diffusion coefficient; zero disables numerical diffusion.
    pub density_diffusion: f64,
    pub gravity: [f64; 2],
    pub cfl: f64,
    pub max_dt: f64,
    /// Clamp negative gauge pressure to zero to avoid free-surface tensile attraction.
    pub free_surface: bool,
}

impl Parameters {
    pub fn water(spacing: f64) -> Self {
        Self {
            spacing,
            h: 1.5 * spacing,
            rest_density: 1000.0,
            sound_speed: 30.0,
            viscosity: 1e-6,
            artificial_viscosity: 0.05,
            density_diffusion: 0.1,
            gravity: [0.0, -9.81],
            cfl: 0.2,
            max_dt: 0.001,
            free_surface: true,
        }
    }

    pub fn pressure(&self, density: f64) -> f64 {
        self.rest_density * self.sound_speed.powi(2) / 7.0
            * ((density / self.rest_density).powi(7) - 1.0)
    }

    pub fn density_from_pressure(&self, pressure: f64) -> f64 {
        self.rest_density
            * (1.0 + 7.0 * pressure / (self.rest_density * self.sound_speed.powi(2)))
                .powf(1.0 / 7.0)
    }

    pub fn local_sound_speed(&self, density: f64) -> f64 {
        self.sound_speed * (density / self.rest_density).powi(3)
    }

    fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("spacing", self.spacing),
            ("h", self.h),
            ("rest_density", self.rest_density),
            ("sound_speed", self.sound_speed),
            ("max_dt", self.max_dt),
            ("cfl", self.cfl),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!("{name} must be finite and positive"));
            }
        }
        if self.h < self.spacing
            || self.cfl > 0.25
            || !self.viscosity.is_finite()
            || self.viscosity < 0.0
            || !self.artificial_viscosity.is_finite()
            || self.artificial_viscosity < 0.0
            || !self.density_diffusion.is_finite()
            || self.density_diffusion < 0.0
            || self.density_diffusion > 1.0
            || self.gravity.iter().any(|v| !v.is_finite())
        {
            return Err(
                "require h >= spacing, CFL <= 0.25, nonnegative viscosity and finite gravity"
                    .into(),
            );
        }
        if !(self.rest_density * self.spacing.powi(2)).is_normal()
            || !self.pressure(2.0 * self.rest_density).is_finite()
        {
            return Err("parameters overflow or underflow physical coefficients".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Domain {
    pub size: [f64; 2],
    /// Nonperiodic axes have fixed, no-slip walls at zero and size[axis].
    pub periodic: [bool; 2],
}

impl Domain {
    fn wrap_positions(&self, positions: &mut [[f64; 2]]) {
        for position in positions {
            for (axis, coordinate) in position.iter_mut().enumerate() {
                if self.periodic[axis] {
                    *coordinate = coordinate.rem_euclid(self.size[axis]);
                }
            }
        }
    }

    fn separation(&self, a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
        let mut r = [a[0] - b[0], a[1] - b[1]];
        for (axis, value) in r.iter_mut().enumerate() {
            if self.periodic[axis] {
                *value -= (*value / self.size[axis]).round() * self.size[axis];
            }
        }
        r
    }
}

pub struct Rates {
    pub acceleration: Vec<[f64; 2]>,
    pub density_rate: Vec<f64>,
}

#[derive(Debug)]
pub struct Diagnostics {
    pub mass: f64,
    pub momentum: [f64; 2],
    pub kinetic_energy: f64,
    pub density_range: [f64; 2],
    pub max_mach: f64,
}

#[derive(Clone)]
pub struct Simulation {
    pub particles: ParticleData,
    parameters: Parameters,
    domain: Domain,
    walls: Vec<[f64; 2]>,
    neighbor_search: NeighborSearch,
    time: f64,
}

impl Simulation {
    pub fn new(
        parameters: Parameters,
        domain: Domain,
        positions: Vec<[f64; 2]>,
    ) -> Result<Self, String> {
        Self::new_with_search(parameters, domain, positions, NeighborSearch::AllPairs)
    }

    pub(crate) fn new_with_search(
        parameters: Parameters,
        domain: Domain,
        mut positions: Vec<[f64; 2]>,
        neighbor_search: NeighborSearch,
    ) -> Result<Self, String> {
        parameters.validate()?;
        for axis in 0..2 {
            let length = domain.size[axis];
            if !length.is_finite()
                || length <= 0.0
                || 2.0 * parameters.h >= length
                || (domain.periodic[axis] && 4.0 * parameters.h >= length)
            {
                return Err("domain lengths must exceed 2h (4h on periodic axes)".into());
            }
            let cells = length / parameters.spacing;
            if (cells - cells.round()).abs() > 1e-8 || cells > 10000.0 {
                return Err("domain lengths must be integer multiples of spacing (at most 10000 cells/axis)".into());
            }
        }
        domain.wrap_positions(&mut positions);
        let grid = neighbor_search.grid(parameters, domain, &positions);
        visit_pairs(&positions, grid.as_ref(), |i, j| {
            if domain.separation(positions[i], positions[j]) == [0.0; 2] {
                return Err(format!(
                    "particle {i}: coincident fluid samples are not a valid discretization"
                ));
            }
            Ok(())
        })?;
        let n = positions.len();
        let particles = ParticleData {
            mass: parameters.rest_density * parameters.spacing.powi(2),
            predicted_positions: positions.clone(),
            positions,
            velocities: vec![[0.0; 2]; n],
            densities: vec![parameters.rest_density; n],
        };
        let s = Self {
            particles,
            parameters,
            domain,
            walls: walls::positions(parameters, domain)?,
            neighbor_search,
            time: 0.0,
        };
        s.validate_state(&s.particles)?;
        Ok(s)
    }

    pub fn time(&self) -> f64 {
        self.time
    }
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }
    pub fn domain(&self) -> Domain {
        self.domain
    }

    fn validate_state(&self, data: &ParticleData) -> Result<(), String> {
        let n = data.positions.len();
        if data.velocities.len() != n
            || data.densities.len() != n
            || data.predicted_positions.len() != n
            || data.mass != self.parameters.rest_density * self.parameters.spacing.powi(2)
        {
            return Err(
                "particle arrays must have equal lengths and mass must match rho0*spacing²".into(),
            );
        }
        for i in 0..n {
            if !data.densities[i].is_finite() || data.densities[i] <= 0.0 {
                return Err(format!(
                    "particle {i}: density must stay finite and positive"
                ));
            }
            for axis in 0..2 {
                let x = data.positions[i][axis];
                if !x.is_finite()
                    || !data.velocities[i][axis].is_finite()
                    || (!self.domain.periodic[axis] && (x < 0.0 || x > self.domain.size[axis]))
                {
                    return Err(format!(
                        "particle {i}: invalid coordinate {x} on axis {axis} or solid-wall penetration; refine spacing/time step"
                    ));
                }
            }
        }
        Ok(())
    }

    fn pressures(&self, data: &ParticleData) -> Vec<f64> {
        data.densities
            .iter()
            .map(|&rho| {
                let pressure = self.parameters.pressure(rho);
                if self.parameters.free_surface {
                    pressure.max(0.0)
                } else {
                    pressure
                }
            })
            .collect()
    }

    pub fn rates(&self) -> Result<Rates, String> {
        self.evaluate(&self.particles)
    }

    fn evaluate(&self, data: &ParticleData) -> Result<Rates, String> {
        self.validate_state(data)?;
        let pressure = self.pressures(data);
        if pressure.iter().any(|v| !v.is_finite()) {
            return Err("equation of state overflow".into());
        }
        let parameters = self.parameters;
        let mut rates = Rates {
            acceleration: vec![parameters.gravity; data.positions.len()],
            density_rate: vec![0.0; data.positions.len()],
        };
        let grid = self
            .neighbor_search
            .grid(parameters, self.domain, &data.positions);
        visit_pairs(&data.positions, grid.as_ref(), |i, j| {
            let r = self.domain.separation(data.positions[i], data.positions[j]);
            let d = r[0].hypot(r[1]);
            if d == 0.0 {
                return Err("coincident fluid samples during integration".into());
            }
            if d >= 2.0 * parameters.h {
                return Ok(());
            }
            let density_i = data.densities[i];
            let density_j = data.densities[j];
            let grad = kernel_derivative(parameters.h, d) / d;
            let dv = [
                data.velocities[i][0] - data.velocities[j][0],
                data.velocities[i][1] - data.velocities[j][1],
            ];
            let compression = data.mass * grad * (dv[0] * r[0] + dv[1] * r[1]);
            rates.density_rate[i] += compression;
            rates.density_rate[j] += compression;
            let diffusion = 2.0
                * parameters.density_diffusion
                * parameters.h
                * parameters.sound_speed
                * (density_i - density_j)
                * grad
                * d
                * d
                / (d * d + 0.01 * parameters.h.powi(2));
            rates.density_rate[i] += data.mass / density_j * diffusion;
            rates.density_rate[j] -= data.mass / density_i * diffusion;
            let pressure_factor = -data.mass
                * (pressure[i] / density_i.powi(2)
                    + pressure[j] / density_j.powi(2)
                    + self.artificial_pressure(density_i, density_j, r, dv))
                * grad;
            let viscous_factor = self.viscous_factor(data.mass, density_i, density_j, d, grad);
            for axis in 0..2 {
                let a = pressure_factor * r[axis] + viscous_factor * dv[axis];
                rates.acceleration[i][axis] += a;
                rates.acceleration[j][axis] -= a;
            }
            Ok(())
        })?;
        self.wall_forces(data, &pressure, &mut rates, grid.as_ref());
        if rates
            .acceleration
            .iter()
            .flatten()
            .chain(&rates.density_rate)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite SPH derivative".into());
        }
        Ok(rates)
    }

    fn viscous_factor(&self, mass: f64, rhoi: f64, rhoj: f64, d: f64, grad: f64) -> f64 {
        // Symmetric Brookshaw/Morris Laplacian; sign dissipates relative velocity.
        4.0 * self.parameters.viscosity * mass / (rhoi + rhoj) * grad * d * d
            / (d * d + 0.01 * self.parameters.h.powi(2))
    }

    fn artificial_pressure(&self, rhoi: f64, rhoj: f64, r: [f64; 2], dv: [f64; 2]) -> f64 {
        let approach = r[0] * dv[0] + r[1] * dv[1];
        if approach >= 0.0 {
            return 0.0;
        }
        let p = self.parameters;
        let c = 0.5 * (p.local_sound_speed(rhoi) + p.local_sound_speed(rhoj));
        -p.artificial_viscosity * c * p.h * approach
            / ((r[0] * r[0] + r[1] * r[1] + 0.01 * p.h * p.h) * 0.5 * (rhoi + rhoj))
    }

    pub fn diagnostics(&self) -> Diagnostics {
        let data = &self.particles;
        let mut d = Diagnostics {
            mass: data.mass * data.positions.len() as f64,
            momentum: [0.0; 2],
            kinetic_energy: 0.0,
            density_range: [self.parameters.rest_density; 2],
            max_mach: 0.0,
        };
        if !data.densities.is_empty() {
            d.density_range = [f64::INFINITY, f64::NEG_INFINITY];
        }
        for (&rho, v) in data.densities.iter().zip(&data.velocities) {
            for (axis, value) in v.iter().enumerate() {
                d.momentum[axis] += data.mass * value;
            }
            d.kinetic_energy += 0.5 * data.mass * (v[0] * v[0] + v[1] * v[1]);
            d.density_range[0] = d.density_range[0].min(rho);
            d.density_range[1] = d.density_range[1].max(rho);
            d.max_mach = d
                .max_mach
                .max(v[0].hypot(v[1]) / self.parameters.local_sound_speed(rho));
        }
        d
    }
}
