use std::f64::consts::PI;

/// Normalized two-dimensional Wendland C2 kernel, support radius 2h.
pub fn kernel(h: f64, r: f64) -> f64 {
    let q = r / h;
    if q >= 2.0 {
        return 0.0;
    }
    7.0 / (4.0 * PI * h * h) * (1.0 - 0.5 * q).powi(4) * (1.0 + 2.0 * q)
}

pub fn kernel_derivative(h: f64, r: f64) -> f64 {
    let q = r / h;
    if q >= 2.0 {
        return 0.0;
    }
    -35.0 / (4.0 * PI * h.powi(3)) * q * (1.0 - 0.5 * q).powi(3)
}
