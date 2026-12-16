//! terrain: the Matterhorn's elevation model, turned so the wind blows along the box's x.
//!
//! data/matterhorn.dem (made by tools/dem.py from Copernicus GLO-30) is a 25 km square of
//! heights around the summit on an azimuthal equidistant grid, east and north in metres. The
//! simulation box is a square of side L placed so the wind enters through its west face (x = 0)
//! whatever the direction it blows from: the box is the map turned about the summit, which sits
//! at 40 % of the way downwind and midway across, leaving the lee room for its clouds.

pub static MATTERHORN: &[u8] = include_bytes!("../data/matterhorn.dem");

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
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]) as f32 / 10.0)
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

/// The terrain of a box, at the resolution the air sees and the one the eye sees.
pub struct Terrain {
    /// Columns of the simulation: nx × ny mean heights (m), row-major in y.
    pub columns: Vec<f32>,
    /// Altitude of the box floor (m), a whole number of cells below the lowest column.
    pub z0: f64,
    /// Heights (m) on a finer (n+1)² vertex grid spanning the box, for drawing.
    pub mesh: Vec<f32>,
    pub mesh_n: usize,
}

impl Terrain {
    /// The terrain of `placement` for an nx × ny grid of cells of edge d, and a drawing grid
    /// of `mesh_n` × `mesh_n` quads.
    pub fn new(dem: &Dem, placement: &Placement, nx: usize, ny: usize, d: f64, mesh_n: usize) -> Terrain {
        let corner = placement.map(placement.side, 0.5 * placement.side);
        assert!(corner[0].hypot(corner[1]) < dem.reach() * 1.5, "the box leaves the DEM");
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
                        sum += dem.height(e, n);
                    }
                }
                columns[j * nx + i] = (sum / (s * s) as f64) as f32;
            }
        }
        let lowest = columns.iter().cloned().fold(f32::INFINITY, f32::min) as f64;
        let z0 = (lowest / d).floor() * d;
        let mut mesh = vec![0.0f32; (mesh_n + 1) * (mesh_n + 1)];
        for j in 0..=mesh_n {
            for i in 0..=mesh_n {
                let x = i as f64 / mesh_n as f64 * nx as f64 * d;
                let y = j as f64 / mesh_n as f64 * ny as f64 * d;
                let [e, n] = placement.map(x, y);
                mesh[j * (mesh_n + 1) + i] = dem.height(e, n) as f32;
            }
        }
        Terrain { columns, z0, mesh, mesh_n }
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
