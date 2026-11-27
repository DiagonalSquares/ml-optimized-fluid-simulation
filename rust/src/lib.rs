//! Physical reference solver, shared particle data, and the historical visual prototype.
pub mod legacy;
pub mod optimized;
pub mod types;
pub mod wcsph;

pub use types::ParticleData;
// Preserve the original public paths for callers outside this repository.
pub use legacy::*;
