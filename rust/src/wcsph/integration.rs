use super::{ParticleData, Rates, Simulation};

impl Simulation {
    fn stable_dt(&self, data: &ParticleData, rates: &Rates) -> f64 {
        let p = self.parameters;
        let max_signal = data
            .densities
            .iter()
            .zip(&data.velocities)
            .map(|(&rho, v)| p.local_sound_speed(rho) + v[0].hypot(v[1]))
            .fold(p.sound_speed, f64::max);
        let max_a = rates
            .acceleration
            .iter()
            .map(|a| a[0].hypot(a[1]))
            .fold(0.0, f64::max);
        p.max_dt
            .min(p.cfl * p.h / max_signal)
            .min(p.cfl * (p.h / max_a).sqrt())
            .min(0.125 * p.h * p.h / p.viscosity)
            .min(0.125 * p.h / (p.density_diffusion * p.sound_speed))
    }

    /// Advance a physical duration using adaptive SSPRK3. Failure leaves the entire state unchanged.
    pub fn advance(&mut self, duration: f64) -> Result<usize, String> {
        if !duration.is_finite() || duration < 0.0 || !(self.time + duration).is_finite() {
            return Err("duration must be finite, nonnegative and representable".into());
        }
        self.validate_state(&self.particles)?;
        if duration == 0.0 {
            return Ok(0);
        }
        let target = self.time + duration;
        if target <= self.time {
            return Err("duration is too small to advance time".into());
        }
        let mut candidate = self.clone();
        let mut steps = 0;
        while candidate.time < target {
            if steps >= 100000 {
                return Err("substep budget exceeded; shorten the requested duration".into());
            }
            let first = candidate.evaluate(&candidate.particles)?;
            let mut dt = candidate
                .stable_dt(&candidate.particles, &first)
                .min(target - candidate.time);
            if !dt.is_finite() || dt <= 0.0 || candidate.time + dt <= candidate.time {
                return Err("time step underflow; inspect the physical state".into());
            }
            let mut attempt = candidate.rk3(dt, &first);
            for _ in 0..16 {
                if attempt.is_ok() {
                    break;
                }
                dt *= 0.5;
                attempt = candidate.rk3(dt, &first);
            }
            let mut next = attempt?;
            candidate.check_compressibility(&next)?;
            if candidate.time + dt <= candidate.time {
                return Err("retry time step underflow".into());
            }
            candidate.domain.wrap_positions(&mut next.positions);
            next.predicted_positions.clone_from(&next.positions);
            candidate.particles = next;
            candidate.time += dt;
            steps += 1;
        }
        *self = candidate;
        Ok(steps)
    }

    fn rk3(&self, dt: f64, first: &Rates) -> Result<ParticleData, String> {
        let base = &self.particles;
        let stage1 = euler(base, first, dt);
        let second = self.evaluate(&stage1)?;
        if dt > self.stable_dt(&stage1, &second) * (1.0 + 1e-10) {
            return Err("intermediate stage requires a smaller time step".into());
        }
        let stage2 = blend(base, &euler(&stage1, &second, dt), 0.25);
        let third = self.evaluate(&stage2)?;
        if dt > self.stable_dt(&stage2, &third) * (1.0 + 1e-10) {
            return Err("intermediate stage requires a smaller time step".into());
        }
        let result = blend(base, &euler(&stage2, &third, dt), 2.0 / 3.0);
        self.validate_state(&result)?;
        Ok(result)
    }

    fn check_compressibility(&self, data: &ParticleData) -> Result<(), String> {
        for (i, (&rho, v)) in data.densities.iter().zip(&data.velocities).enumerate() {
            if (rho / self.parameters.rest_density - 1.0).abs() > 0.02 {
                let mach = v[0].hypot(v[1]) / self.parameters.local_sound_speed(rho);
                return Err(format!(
                    "particle {i}: weak-compressibility limit exceeded (rho={rho}, Mach={mach}); increase sound speed/resolution or use a different formulation"
                ));
            }
        }
        Ok(())
    }
}

fn euler(data: &ParticleData, rates: &Rates, dt: f64) -> ParticleData {
    let mut result = data.clone();
    for i in 0..data.positions.len() {
        for axis in 0..2 {
            result.positions[i][axis] += dt * data.velocities[i][axis];
            result.velocities[i][axis] += dt * rates.acceleration[i][axis];
        }
        result.densities[i] += dt * rates.density_rate[i];
    }
    result
}

fn blend(base: &ParticleData, stage: &ParticleData, weight: f64) -> ParticleData {
    let base_weight = 1.0 - weight;
    let mut result = base.clone();
    for i in 0..base.positions.len() {
        for axis in 0..2 {
            result.positions[i][axis] =
                base_weight * base.positions[i][axis] + weight * stage.positions[i][axis];
            result.velocities[i][axis] =
                base_weight * base.velocities[i][axis] + weight * stage.velocities[i][axis];
        }
        result.densities[i] = base_weight * base.densities[i] + weight * stage.densities[i];
    }
    result
}
