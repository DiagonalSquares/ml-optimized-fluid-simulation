use simulation_project::{ParticleData, wcsph::Rates};

pub fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "index {i}: {actual} vs {expected}"
        );
    }
}

pub fn assert_particles(actual: &ParticleData, expected: &ParticleData) {
    assert_bits(&[actual.mass], &[expected.mass]);
    assert_bits(
        actual.positions.as_flattened(),
        expected.positions.as_flattened(),
    );
    assert_bits(
        actual.predicted_positions.as_flattened(),
        expected.predicted_positions.as_flattened(),
    );
    assert_bits(
        actual.velocities.as_flattened(),
        expected.velocities.as_flattened(),
    );
    assert_bits(&actual.densities, &expected.densities);
}

pub fn assert_rates(actual: &Rates, expected: &Rates) {
    assert_bits(
        actual.acceleration.as_flattened(),
        expected.acceleration.as_flattened(),
    );
    assert_bits(&actual.density_rate, &expected.density_rate);
}
