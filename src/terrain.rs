//! terrain: the Matterhorn's elevation model, turned so the wind blows along the box's x.
//!
//! data/matterhorn.dem (made by tools/dem.py from Copernicus GLO-30) is a 25 km square of
//! heights around the summit on an azimuthal equidistant grid, east and north in metres;
//! data/alps.dem the same at 150 m over 150 km, for the land drawn beyond. The
//! simulation box is a square of side L placed so the wind enters through its west face (x = 0)
//! whatever the direction it blows from: the box is the map turned about the summit, which sits
//! at 40 % of the way downwind and midway across, leaving the lee room for its clouds.

pub static MATTERHORN: &[u8] = include_bytes!("../data/matterhorn.dem");
pub static ALPS: &[u8] = include_bytes!("../data/alps.dem");

pub struct Dem {
    n: usize,
    spacing: f64,
    heights: Vec<f32>,
}

impl Dem {
    pub fn parse(bytes: &[u8]) -> Dem {
        assert_eq!(&bytes[0..4], b"DEM1", "not a DEM1 file");
        let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        let n = word(4) as usize;
        let spacing = f32::from_bits(word(8)) as f64;
        let heights = bytes[20..20 + 2 * n * n]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b) as f32 / 10.0)
            .collect();
        Dem { n, spacing, heights }
    }

    /// Height (m) at `east`, `north` metres from the summit, bilinear between samples.
    pub fn height(&self, east: f64, north: f64) -> f64 {
        let half = (self.n - 1) as f64 / 2.0;
        let x = (east / self.spacing + half).clamp(0.0, (self.n - 1) as f64);
        let y = (north / self.spacing + half).clamp(0.0, (self.n - 1) as f64);
        let (i, j) = ((x as usize).min(self.n - 2), (y as usize).min(self.n - 2));
        let (fx, fy) = (x - i as f64, y - j as f64);
        let h = |i: usize, j: usize| self.heights[j * self.n + i] as f64;
        (1.0 - fy) * ((1.0 - fx) * h(i, j) + fx * h(i + 1, j)) + fy * ((1.0 - fx) * h(i, j + 1) + fx * h(i + 1, j + 1))
    }

    /// Half the side of the square the DEM covers (m).
    pub fn reach(&self) -> f64 {
        (self.n - 1) as f64 * self.spacing / 2.0
    }
}

/// Where the box lies on the map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    /// Side of the box (m).
    pub side: f64,
    /// Direction the wind blows from, degrees clockwise from north (270: a westerly).
    pub wind_from: f64,
}

impl Placement {
    /// Unit vectors, in (east, north), of the box's x (downwind) and y (to the wind's left).
    pub fn axes(&self) -> ([f64; 2], [f64; 2]) {
        let to = (self.wind_from + 180.0).to_radians();
        let x = [to.sin(), to.cos()];
        ([x[0], x[1]], [-x[1], x[0]])
    }

    /// (east, north) from the summit of the box point (x, y), in metres.
    pub fn map(&self, x: f64, y: f64) -> [f64; 2] {
        let (ex, ey) = self.axes();
        let (a, b) = (x - 0.4 * self.side, y - 0.5 * self.side);
        [a * ex[0] + b * ey[0], a * ex[1] + b * ey[1]]
    }

    /// The box point (x, y) of (east, north) from the summit.
    pub fn unmap(&self, east: f64, north: f64) -> [f64; 2] {
        let (ex, ey) = self.axes();
        [east * ex[0] + north * ex[1] + 0.4 * self.side, east * ey[0] + north * ey[1] + 0.5 * self.side]
    }
}

/// Heights for drawing, on a square grid aligned with the box: `n` × `n` samples `spacing`
/// apart, the first at `origin` (box coordinates, m).
pub struct Heightmap {
    pub heights: Vec<f32>,
    pub n: usize,
    pub origin: [f64; 2],
    pub spacing: f64,
}

impl Heightmap {
    /// `dem` resampled on `n` × `n` samples across `side` metres centred on box point `centre`.
    pub fn new(dem: &Dem, placement: &Placement, centre: [f64; 2], side: f64, n: usize) -> Heightmap {
        let spacing = side / (n - 1) as f64;
        let origin = [centre[0] - 0.5 * side, centre[1] - 0.5 * side];
        let mut heights = vec![0.0f32; n * n];
        for j in 0..n {
            for i in 0..n {
                let [e, north] = placement.map(origin[0] + i as f64 * spacing, origin[1] + j as f64 * spacing);
                heights[j * n + i] = dem.height(e, north) as f32;
            }
        }
        Heightmap { heights, n, origin, spacing }
    }

    pub fn covers(&self, x: f64, y: f64) -> bool {
        let side = (self.n - 1) as f64 * self.spacing;
        (0.0..=side).contains(&(x - self.origin[0])) && (0.0..=side).contains(&(y - self.origin[1]))
    }

    /// Height (m) at box point (x, y), bilinear, clamped to the grid.
    pub fn height(&self, x: f64, y: f64) -> f64 {
        let top = (self.n - 1) as f64;
        let gx = ((x - self.origin[0]) / self.spacing).clamp(0.0, top);
        let gy = ((y - self.origin[1]) / self.spacing).clamp(0.0, top);
        let (i, j) = ((gx as usize).min(self.n - 2), (gy as usize).min(self.n - 2));
        let (fx, fy) = (gx - i as f64, gy - j as f64);
        let h = |i: usize, j: usize| self.heights[j * self.n + i] as f64;
        (1.0 - fy) * ((1.0 - fx) * h(i, j) + fx * h(i + 1, j)) + fy * ((1.0 - fx) * h(i, j + 1) + fx * h(i + 1, j + 1))
    }
}

/// The terrain of a box, at the resolution the air sees and the ones the eye sees.
pub struct Terrain {
    /// Columns of the simulation: nx × ny mean heights (m), row-major in y.
    pub columns: Vec<f32>,
    /// Altitude of the box floor (m), a whole number of cells below the lowest column.
    pub z0: f64,
    /// The mountains around the box, 25 km across at 25 m.
    pub near: Heightmap,
    /// The Alps beyond, 150 km across at 150 m.
    pub far: Heightmap,
}

impl Terrain {
    /// The terrain of `placement` for an nx × ny grid of cells of edge d, from the elevation
    /// models `near` (the Matterhorn's) and `far` (the Alps').
    pub fn new(near: &Dem, far: &Dem, placement: &Placement, nx: usize, ny: usize, d: f64) -> Terrain {
        let corner = placement.map(placement.side, 0.5 * placement.side);
        assert!(corner[0].hypot(corner[1]) < near.reach() * 1.5, "the box leaves the DEM");
        // Each column is the mean of s × s samples within it, s enough to see every DEM sample.
        let s = ((d / 12.5).ceil() as usize).max(1);
        let mut columns = vec![0.0f32; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let mut sum = 0.0;
                for b in 0..s {
                    for a in 0..s {
                        let x = (i as f64 + (a as f64 + 0.5) / s as f64) * d;
                        let y = (j as f64 + (b as f64 + 0.5) / s as f64) * d;
                        let [e, n] = placement.map(x, y);
                        sum += near.height(e, n);
                    }
                }
                columns[j * nx + i] = (sum / (s * s) as f64) as f32;
            }
        }
        let lowest = columns.iter().cloned().fold(f32::INFINITY, f32::min) as f64;
        let z0 = (lowest / d).floor() * d;
        let centre = [0.5 * nx as f64 * d, 0.5 * ny as f64 * d];
        Terrain {
            columns,
            z0,
            near: Heightmap::new(near, placement, centre, 25000.0, 1001),
            far: Heightmap::new(far, placement, centre, 150000.0, 1001),
        }
    }

    /// Height (m) of the ground drawn at box point (x, y).
    pub fn height(&self, x: f64, y: f64) -> f64 {
        if self.near.covers(x, y) { self.near.height(x, y) } else { self.far.height(x, y) }
    }

    /// How many cells of each column are rock: the cells whose centre lies under its height,
    /// leaving at least two cells of air.
    pub fn floors(&self, nz: usize, d: f64) -> Vec<u32> {
        self.columns
            .iter()
            .map(|&h| (((h as f64 - self.z0) / d).round().max(0.0) as u32).min(nz as u32 - 2))
            .collect()
    }
}
