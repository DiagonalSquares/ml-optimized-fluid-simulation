use super::{Domain, Parameters};

const CELL_WIDTH_ROUNDING_MARGIN: f64 = 1e-8;

#[derive(Clone, Copy)]
pub(crate) enum NeighborSearch {
    AllPairs,
    SortedGrid,
}

impl NeighborSearch {
    pub(super) fn grid(
        self,
        parameters: Parameters,
        domain: Domain,
        positions: &[[f64; 2]],
    ) -> Option<Grid> {
        match self {
            Self::AllPairs => None,
            Self::SortedGrid => Grid::new(2.0 * parameters.h, domain, positions),
        }
    }
}

struct Axis {
    length: f64,
    cell_width: f64,
    count: u32,
    periodic: bool,
}

impl Axis {
    fn new(length: f64, periodic: bool, min_width: f64) -> Self {
        let count = ((length / min_width) as u32).max(1);
        Self {
            length,
            cell_width: length / f64::from(count),
            count,
            periodic,
        }
    }

    fn can_index(&self, coordinate: f64) -> bool {
        if self.periodic {
            (-self.length..=2.0 * self.length).contains(&coordinate)
        } else {
            (0.0..=self.length).contains(&coordinate)
        }
    }

    fn cell(&self, coordinate: f64) -> u32 {
        let x = if self.periodic {
            coordinate.rem_euclid(self.length)
        } else {
            coordinate
        };
        ((x / self.cell_width) as u32).min(self.count - 1)
    }

    fn neighbors(&self, coordinate: f64) -> impl Iterator<Item = u32> + '_ {
        let cell = self.cell(coordinate);
        let (start, end) = if self.periodic {
            let start = cell + self.count - 1;
            (start, start + self.count.min(3))
        } else {
            (cell.saturating_sub(1), (cell + 2).min(self.count))
        };
        (start..end).map(|index| index % self.count)
    }
}

pub(super) struct Grid {
    columns: Axis,
    rows: Axis,
    sorted_keys: Vec<[u32; 2]>,
    occupied_cells: Vec<[u32; 3]>,
}

impl Grid {
    fn new(support: f64, domain: Domain, positions: &[[f64; 2]]) -> Option<Self> {
        let particle_count = u32::try_from(positions.len()).ok()?;
        let min_width = support * (1.0 + CELL_WIDTH_ROUNDING_MARGIN);
        let columns = Axis::new(domain.size[0], domain.periodic[0], min_width);
        let rows = Axis::new(domain.size[1], domain.periodic[1], min_width);
        let mut sorted_keys = Vec::with_capacity(positions.len());
        for (id, &[x, y]) in (0..particle_count).zip(positions) {
            if !columns.can_index(x) || !rows.can_index(y) {
                return None;
            }
            let key = rows.cell(y) * columns.count + columns.cell(x);
            sorted_keys.push([key, id]);
        }
        sorted_keys.sort_unstable();

        let mut occupied_cells: Vec<[u32; 3]> = Vec::new();
        for (index, &[key, _]) in (0..particle_count).zip(&sorted_keys) {
            match occupied_cells.last_mut() {
                Some([previous_key, _, end]) if *previous_key == key => *end = index + 1,
                _ => occupied_cells.push([key, index, index + 1]),
            }
        }
        Some(Self {
            columns,
            rows,
            sorted_keys,
            occupied_cells,
        })
    }

    pub(super) fn collect_neighbors(&self, [x, y]: [f64; 2], ids: &mut Vec<u32>) {
        ids.clear();
        for row in self.rows.neighbors(y) {
            for column in self.columns.neighbors(x) {
                let key = row * self.columns.count + column;
                if let Ok(index) = self
                    .occupied_cells
                    .binary_search_by_key(&key, |cell| cell[0])
                {
                    let [_, start, end] = self.occupied_cells[index];
                    ids.extend(
                        self.sorted_keys[start as usize..end as usize]
                            .iter()
                            .map(|&[_, id]| id),
                    );
                }
            }
        }
        ids.sort_unstable();
    }
}

pub(super) fn visit_pairs(
    positions: &[[f64; 2]],
    grid: Option<&Grid>,
    mut visit: impl FnMut(usize, usize) -> Result<(), String>,
) -> Result<(), String> {
    if let Some(grid) = grid {
        let mut neighbors = Vec::new();
        for (i, &position) in positions.iter().enumerate() {
            grid.collect_neighbors(position, &mut neighbors);
            let start = neighbors.partition_point(|&id| id as usize <= i);
            for &j in &neighbors[start..] {
                visit(i, j as usize)?;
            }
        }
    } else {
        for i in 0..positions.len() {
            for j in i + 1..positions.len() {
                visit(i, j)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/support/wcsph_workloads.rs"]
mod workloads;

#[cfg(test)]
mod tests {
    use super::{Domain, NeighborSearch, Parameters, visit_pairs};

    #[test]
    fn grid_skips_distant_cells_and_visits_wrapped_pairs_once() {
        let parameters = Parameters::water(0.0625);
        let domain = Domain {
            size: [4.0, 4.0],
            periodic: [true, false],
        };
        let positions = [[0.02, 0.0], [2.0, 2.0], [3.96, 0.0], [3.0, 3.0]];
        let grid = NeighborSearch::SortedGrid
            .grid(parameters, domain, &positions)
            .unwrap();
        let mut pairs = Vec::new();
        visit_pairs(&positions, Some(&grid), |i, j| {
            pairs.push((i, j));
            Ok(())
        })
        .unwrap();
        assert_eq!(pairs, [(0, 2)]);
    }

    #[test]
    fn candidate_work_matches_geometry_across_workloads() {
        use super::workloads::{Layout, SPACING, WORKLOADS};
        use crate::wcsph::{kernel, walls};

        println!(
            "layout,particles,active_fluid_pairs,reference_fluid_candidates,grid_fluid_candidates,reference_wall_samples,grid_wall_samples"
        );
        let parameters = Parameters::water(SPACING);
        let radius = 2.0 * parameters.h;
        for workload in WORKLOADS {
            let domain = Domain {
                size: workload.size(),
                periodic: workload.periodic(),
            };
            let positions = workload.positions();
            let grid = NeighborSearch::SortedGrid
                .grid(parameters, domain, &positions)
                .unwrap();
            let mut pairs = [0; 2];
            let mut active = [0; 2];
            for (index, search) in [None, Some(&grid)].into_iter().enumerate() {
                visit_pairs(&positions, search, |i, j| {
                    pairs[index] += 1;
                    let [x, y] = domain.separation(positions[i], positions[j]);
                    active[index] += usize::from(x.hypot(y) < radius);
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(active[0], active[1]);
            assert_eq!(pairs[0], positions.len() * (positions.len() - 1) / 2);
            assert!(pairs[1] <= pairs[0]);
            if workload.layout == Layout::Clustered {
                assert_eq!(pairs, active);
            } else if workload.count() >= 576 {
                assert!(pairs[1] < pairs[0]);
            }

            let walls = walls::positions(parameters, domain).unwrap();
            let reference_wall_samples = walls.len() * positions.len();
            let mut grid_wall_samples = 0;
            let mut neighbors = Vec::new();
            for wall in walls {
                grid.collect_neighbors(wall, &mut neighbors);
                grid_wall_samples += neighbors.len();
                let active_wall_sample = |position| {
                    let [x, y] = domain.separation(wall, position);
                    kernel(parameters.h, x.hypot(y)) > 0.0
                };
                let expected = positions.iter().filter(|&&p| active_wall_sample(p)).count();
                let actual = neighbors
                    .iter()
                    .filter(|&&i| active_wall_sample(positions[i as usize]))
                    .count();
                assert_eq!(actual, expected);
            }
            if workload.layout == Layout::Channel {
                assert!(grid_wall_samples < reference_wall_samples);
            }
            println!(
                "{},{},{},{},{},{reference_wall_samples},{grid_wall_samples}",
                workload.layout.name(),
                positions.len(),
                active[0],
                pairs[0],
                pairs[1],
            );
        }
    }
}
