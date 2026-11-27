struct GridConfig {
    extent: vec2f,
    cell_width: vec2f,
    dimensions: vec2u,
    periodic: vec2u,
    particle_count: u32,
}

struct SortPass {
    width: u32,
    stride: u32,
}

struct CellRange {
    start: u32,
    end: u32,
}

const tile_size = 128u;
const invalid = 0xffffffffu;

@group(0) @binding(0) var<uniform> grid: GridConfig;
@group(0) @binding(1) var<storage, read> position_bits: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> pairs: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> ranges: array<CellRange>;
@group(0) @binding(4) var<storage, read_write> candidate_counts: array<u32>;
@group(1) @binding(0) var<uniform> sort_pass: SortPass;

var<workgroup> tile: array<vec2u, tile_size>;

fn axis_cell(value: f32, axis: u32) -> u32 {
    let extent = grid.extent[axis];
    var coordinate = value;
    if grid.periodic[axis] != 0u {
        if coordinate < 0.0 {
            coordinate += extent;
        }
        if coordinate >= extent {
            coordinate -= extent;
        }
        if coordinate >= extent {
            coordinate -= extent;
        }
    }
    return min(u32(coordinate / grid.cell_width[axis]), grid.dimensions[axis] - 1u);
}

fn cell_key(bits: vec2u) -> u32 {
    if any((bits & vec2u(0x7f800000u)) == vec2u(0x7f800000u)) {
        return invalid;
    }
    let point = bitcast<vec2f>(bits);
    let periodic = grid.periodic != vec2u(0u);
    let lower = select(vec2f(0.0), -grid.extent, periodic);
    let upper = select(grid.extent, 2.0 * grid.extent, periodic);
    if any(point < lower) || any(point > upper) {
        return invalid;
    }
    return axis_cell(point.x, 0u) + axis_cell(point.y, 1u) * grid.dimensions.x;
}

fn less(a: vec2u, b: vec2u) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

fn should_swap(a: vec2u, b: vec2u, ascending: bool) -> bool {
    return select(less(a, b), less(b, a), ascending);
}

fn sort_tile(id: u32, lane: u32, width: u32, first_stride: u32) {
    for (var stride = first_stride; stride > 0u; stride /= 2u) {
        let other = lane ^ stride;
        if lane < other {
            let a = tile[lane];
            let b = tile[other];
            if should_swap(a, b, (id & width) == 0u) {
                tile[lane] = b;
                tile[other] = a;
            }
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(tile_size)
fn build_keys(@builtin(global_invocation_id) global: vec3u, @builtin(local_invocation_index) lane: u32) {
    let id = global.x;
    var pair = vec2u(invalid);
    if id < grid.particle_count {
        pair = vec2u(cell_key(position_bits[id]), id);
    }
    tile[lane] = pair;
    workgroupBarrier();
    for (var width = 2u; width <= tile_size; width *= 2u) {
        sort_tile(id, lane, width, width / 2u);
    }
    pairs[id] = tile[lane];
}

@compute @workgroup_size(tile_size)
fn merge_pairs(@builtin(global_invocation_id) global: vec3u) {
    let id = global.x;
    let other = id ^ sort_pass.stride;
    if id < other {
        let a = pairs[id];
        let b = pairs[other];
        if should_swap(a, b, (id & sort_pass.width) == 0u) {
            pairs[id] = b;
            pairs[other] = a;
        }
    }
}

@compute @workgroup_size(tile_size)
fn merge_tile(@builtin(global_invocation_id) global: vec3u, @builtin(local_invocation_index) lane: u32) {
    let id = global.x;
    tile[lane] = pairs[id];
    workgroupBarrier();
    sort_tile(id, lane, sort_pass.width, tile_size / 2u);
    pairs[id] = tile[lane];
}

@compute @workgroup_size(tile_size)
fn write_ranges(@builtin(global_invocation_id) global: vec3u) {
    let id = global.x;
    if id >= grid.particle_count {
        return;
    }
    let key = pairs[id].x;
    if key == invalid {
        return;
    }
    if id == 0u || pairs[id - 1u].x != key {
        ranges[key].start = id;
    }
    if id + 1u == grid.particle_count || pairs[id + 1u].x != key {
        ranges[key].end = id + 1u;
    }
}

fn neighbor_span(cell: u32, dimension: u32, periodic: u32) -> vec2u {
    if periodic != 0u {
        let start = cell + dimension - 1u;
        return vec2u(start, start + min(dimension, 3u));
    }
    let start = max(cell, 1u) - 1u;
    return vec2u(start, min(cell + 2u, dimension));
}

@compute @workgroup_size(tile_size)
fn count_candidates(@builtin(global_invocation_id) global: vec3u) {
    let id = global.x;
    if id >= grid.particle_count {
        return;
    }
    let key = cell_key(position_bits[id]);
    if key == invalid {
        candidate_counts[id] = 0u;
        return;
    }
    let columns = neighbor_span(key % grid.dimensions.x, grid.dimensions.x, grid.periodic.x);
    let rows = neighbor_span(key / grid.dimensions.x, grid.dimensions.y, grid.periodic.y);
    var count = 0u;
    for (var row = rows.x; row < rows.y; row += 1u) {
        for (var column = columns.x; column < columns.y; column += 1u) {
            let range = ranges[column % grid.dimensions.x + (row % grid.dimensions.y) * grid.dimensions.x];
            count += range.end - range.start;
        }
    }
    candidate_counts[id] = count - 1u;
}
