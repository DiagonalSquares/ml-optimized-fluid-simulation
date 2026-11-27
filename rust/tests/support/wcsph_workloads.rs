pub const SPACING: f64 = 0.03125;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Periodic,
    Sparse,
    Clustered,
    Channel,
}

impl Layout {
    pub fn name(self) -> &'static str {
        match self {
            Self::Periodic => "periodic",
            Self::Sparse => "sparse",
            Self::Clustered => "clustered",
            Self::Channel => "channel",
        }
    }
}

#[derive(Clone, Copy)]
pub struct Workload {
    pub layout: Layout,
    dimensions: [usize; 2],
}

pub const WORKLOADS: [Workload; 7] = [
    Workload {
        layout: Layout::Periodic,
        dimensions: [8, 8],
    },
    Workload {
        layout: Layout::Periodic,
        dimensions: [24, 24],
    },
    Workload {
        layout: Layout::Periodic,
        dimensions: [40, 40],
    },
    Workload {
        layout: Layout::Sparse,
        dimensions: [24, 24],
    },
    Workload {
        layout: Layout::Clustered,
        dimensions: [24, 24],
    },
    Workload {
        layout: Layout::Channel,
        dimensions: [30, 20],
    },
    Workload {
        layout: Layout::Channel,
        dimensions: [48, 32],
    },
];

impl Workload {
    pub fn count(self) -> usize {
        self.dimensions[0] * self.dimensions[1]
    }

    pub fn size(self) -> [f64; 2] {
        let stride = if self.layout == Layout::Sparse {
            4.0
        } else {
            1.0
        };
        self.dimensions.map(|cells| cells as f64 * SPACING * stride)
    }

    pub fn periodic(self) -> [bool; 2] {
        [true, self.layout != Layout::Channel]
    }

    pub fn positions(self) -> Vec<[f64; 2]> {
        let [columns, rows] = self.dimensions;
        let [size_x, size_y] = self.size();
        let step = match self.layout {
            Layout::Sparse => [4.0 * SPACING; 2],
            Layout::Clustered => [2.0 * SPACING / columns as f64, 2.0 * SPACING / rows as f64],
            _ => [SPACING; 2],
        };
        let origin = if self.layout == Layout::Clustered {
            [0.5 * size_x - SPACING, 0.5 * size_y - SPACING]
        } else {
            [0.0; 2]
        };
        (0..self.count())
            .map(|i| {
                [
                    origin[0] + (i % columns) as f64 * step[0] + 0.5 * step[0],
                    origin[1] + (i / columns) as f64 * step[1] + 0.5 * step[1],
                ]
            })
            .collect()
    }
}
