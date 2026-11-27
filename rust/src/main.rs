use piston_window::{EventLoop, UpdateEvent, Window};
use simulation_project::wcsph::{Domain, Parameters, Simulation};

fn channel_reference() -> Result<Simulation, String> {
    let mut parameters = Parameters::water(0.04);
    parameters.viscosity = 0.01;
    parameters.gravity = [0.02, 0.0];
    parameters.artificial_viscosity = 0.0;
    parameters.density_diffusion = 0.0;
    parameters.free_surface = false;
    let domain = Domain {
        size: [1.2, 0.8],
        periodic: [true, false],
    };
    let positions = (0..600)
        .map(|i| {
            [
                ((i % 30) as f64 + 0.5) * parameters.spacing,
                ((i / 30) as f64 + 0.5) * parameters.spacing,
            ]
        })
        .collect();
    let mut simulation = Simulation::new(parameters, domain, positions)?;
    for (position, velocity) in simulation
        .particles
        .positions
        .iter()
        .zip(&mut simulation.particles.velocities)
    {
        velocity[0] = parameters.gravity[0] / (2.0 * parameters.viscosity)
            * position[1]
            * (domain.size[1] - position[1]);
    }
    Ok(simulation)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut simulation = channel_reference().map_err(std::io::Error::other)?;
    let parameters = simulation.parameters();
    let domain = simulation.domain();
    let mut window: piston_window::PistonWindow =
        piston_window::WindowSettings::new("WCSPH reference — laminar channel", [1200, 800])
            .exit_on_esc(true)
            .build()?;
    window.set_ups(60);
    window.set_max_fps(60);

    while let Some(event) = window.next() {
        if let Some(update) = event.update_args() {
            simulation
                .advance(update.dt)
                .map_err(std::io::Error::other)?;
        }
        // Resize affects only the camera; it never changes the physical domain or kernel.
        let size = window.size();
        let scale = (size.width / domain.size[0]).min(size.height / domain.size[1]);
        let radius = parameters.spacing * scale * 0.3;
        window.draw_2d(&event, |context, graphics, _| {
            piston_window::clear([0.08, 0.10, 0.14, 1.0], graphics);
            for position in &simulation.particles.positions {
                let rectangle = [
                    position[0] * scale - radius,
                    size.height - position[1] * scale - radius,
                    2.0 * radius,
                    2.0 * radius,
                ];
                piston_window::ellipse(
                    [0.25, 0.65, 0.95, 1.0],
                    rectangle,
                    context.transform,
                    graphics,
                );
            }
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn native_channel_setup_advances_without_a_window() {
        let mut simulation = super::channel_reference().unwrap();
        simulation.advance(0.1).unwrap();
        assert!((simulation.time() - 0.1).abs() < 1e-12);
        assert_eq!(simulation.particles.positions.len(), 600);
    }
}
