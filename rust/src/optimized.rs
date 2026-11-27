use crate::ParticleData;
use crate::wcsph::{self, NeighborSearch};

pub use crate::wcsph::{Diagnostics, Domain, Parameters, Rates};

#[derive(Clone)]
pub struct Simulation(wcsph::Simulation);

impl Simulation {
    pub fn new(
        parameters: Parameters,
        domain: Domain,
        positions: Vec<[f64; 2]>,
    ) -> Result<Self, String> {
        wcsph::Simulation::new_with_search(
            parameters,
            domain,
            positions,
            NeighborSearch::SortedGrid,
        )
        .map(Self)
    }

    pub fn particles(&self) -> &ParticleData {
        &self.0.particles
    }

    pub fn particles_mut(&mut self) -> &mut ParticleData {
        &mut self.0.particles
    }

    pub fn time(&self) -> f64 {
        self.0.time()
    }

    pub fn parameters(&self) -> Parameters {
        self.0.parameters()
    }

    pub fn domain(&self) -> Domain {
        self.0.domain()
    }

    pub fn rates(&self) -> Result<Rates, String> {
        self.0.rates()
    }

    pub fn advance(&mut self, duration: f64) -> Result<usize, String> {
        self.0.advance(duration)
    }

    pub fn diagnostics(&self) -> Diagnostics {
        self.0.diagnostics()
    }
}
