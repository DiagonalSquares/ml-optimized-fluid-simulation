//! Historical pixel-based visual solver, retained for comparisons and compatibility.
pub mod api;
pub mod optimization;
pub mod physics;
pub mod simulation;
pub mod sph;

#[cfg(feature = "native")]
pub mod visualization;

pub use optimization::*;
pub use physics::*;
pub use simulation::*;
pub use sph::*;

#[cfg(feature = "native")]
pub use visualization::*;
