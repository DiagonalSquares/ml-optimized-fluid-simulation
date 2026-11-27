struct FluidParameters {
    size: vec2f,
    dimensions: vec2u,
    support: f32,
    mass: f32,
    h: f32,
    sound_speed: f32,
    viscosity: f32,
    diffusion: f32,
    dt: f32,
    particle_count: u32,
    rest_density: f32,
    artificial_viscosity: f32,
}

const pi = 3.141592653589793;

@group(0) @binding(0) var<uniform> fluid: FluidParameters;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> motion: array<vec4f>;
@group(0) @binding(3) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(4) var<storage, read> cell_ranges: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> rates: array<vec4f>;
@group(0) @binding(6) var<storage, read> base_positions: array<vec2f>;
@group(0) @binding(7) var<storage, read> base_motion: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> next_positions: array<vec2f>;
@group(0) @binding(9) var<storage, read_write> next_motion: array<vec4f>;

fn cube(x: f32) -> f32 {
    return x * x * x;
}

fn pressure_term(density: f32) -> f32 {
    let ratio = density / fluid.rest_density;
    let ratio_cubed = cube(ratio);
    let pressure = fluid.rest_density * fluid.sound_speed * fluid.sound_speed / 7.0
        * (ratio_cubed * ratio_cubed * ratio - 1.0);
    return pressure / (density * density);
}

@compute @workgroup_size(128)
fn evaluate(@builtin(global_invocation_id) index: vec3u) {
    if index.x >= fluid.particle_count {
        return;
    }
    let pair = pairs[index.x];
    let id = pair.y;
    let key = pair.x;
    if key == 0xffffffffu {
        rates[id] = vec4f(0.0);
        return;
    }
    let position = positions[id];
    let velocity = motion[id].xy;
    let density = motion[id].z;
    let pressure = pressure_term(density);
    let columns = fluid.dimensions.x;
    let rows = fluid.dimensions.y;
    let first_column = key % columns + columns - 1u;
    let first_row = key / columns + rows - 1u;
    var acceleration = vec2f(0.0);
    var density_rate = 0.0;
    for (var y = 0u; y < min(rows, 3u); y += 1u) {
        for (var x = 0u; x < min(columns, 3u); x += 1u) {
            let cell = ((first_row + y) % rows) * columns + (first_column + x) % columns;
            let range = cell_ranges[cell];
            for (var index_in_cell = range.x; index_in_cell < range.y; index_in_cell += 1u) {
                let neighbor = pairs[index_in_cell].y;
                var r = position - positions[neighbor];
                r -= round(r / fluid.size) * fluid.size;
                let distance = length(r);
                if distance == 0.0 || distance >= fluid.support {
                    continue;
                }

                let q = distance / fluid.h;
                let gradient = -35.0 / (4.0 * pi * cube(fluid.h)) * q * cube(1.0 - 0.5 * q) / distance;
                let other_density = motion[neighbor].z;
                let relative_velocity = velocity - motion[neighbor].xy;
                let approach = dot(relative_velocity, r);
                let distance_squared = distance * distance;
                let denominator = distance_squared + 0.01 * fluid.h * fluid.h;
                let density_sum = density + other_density;

                var acoustic_pressure = 0.0;
                if approach < 0.0 {
                    let sound = 0.5 * fluid.sound_speed
                        * (cube(density / fluid.rest_density) + cube(other_density / fluid.rest_density));
                    acoustic_pressure = -fluid.artificial_viscosity * sound * fluid.h * approach
                        / (denominator * 0.5 * density_sum);
                }

                let pressure_factor = -fluid.mass * (pressure + pressure_term(other_density) + acoustic_pressure) * gradient;
                let viscous_factor = 4.0 * fluid.viscosity * fluid.mass / density_sum * gradient * distance_squared / denominator;
                let diffusive_rate = 2.0 * fluid.diffusion * fluid.h * fluid.sound_speed
                    * (density - other_density) * gradient * distance_squared / denominator;
                acceleration += pressure_factor * r + viscous_factor * relative_velocity;
                density_rate += fluid.mass * gradient * approach + fluid.mass / other_density * diffusive_rate;
            }
        }
    }
    rates[id] = vec4f(acceleration, density_rate, 0.0);
}

fn integrate(id: u32, weight: f32, wrap: bool) {
    if id >= fluid.particle_count {
        return;
    }
    let euler_position = positions[id] + fluid.dt * motion[id].xy;
    let euler_motion = motion[id] + fluid.dt * rates[id];
    var position = (1.0 - weight) * base_positions[id] + weight * euler_position;
    if wrap {
        position -= floor(position / fluid.size) * fluid.size;
    }
    next_positions[id] = position;
    next_motion[id] = (1.0 - weight) * base_motion[id] + weight * euler_motion;
}

@compute @workgroup_size(128)
fn stage_one(@builtin(global_invocation_id) index: vec3u) {
    integrate(index.x, 1.0, false);
}

@compute @workgroup_size(128)
fn stage_two(@builtin(global_invocation_id) index: vec3u) {
    integrate(index.x, 0.25, false);
}

@compute @workgroup_size(128)
fn stage_three(@builtin(global_invocation_id) index: vec3u) {
    integrate(index.x, 2.0 / 3.0, true);
}
