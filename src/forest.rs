//! forest: the plants of the box's ground, alive on the GPU (ecology.wgsl, species.wgsl).
//!
//! The ground is a grid of 15 m cells, a thousand a side in a 15 km box: a million stands
//! where 2013 had 30 × 30 plants. Each frame the forest lives the ecological time the
//! simulated time stands for, a year per ten simulated minutes, in the weather the atmosphere
//! makes; then it tells the atmosphere how much of each column it covers. A new forest is first
//! grown for four centuries in the climate of the sounding alone.

use crate::atmosphere::Atmosphere;
use crate::gpu::{Gpu, Kernel, Slot, whole};
use crate::shaders;
use crate::terrain::{Placement, Terrain};

/// Edge of an ecology cell (m).
pub const CELL: f64 = 15.0;
/// Simulated seconds an ecological year takes.
pub const YEAR: f64 = 600.0;
/// Years a new forest is grown for, in steps of two.
const SPINUP: u32 = 200;

/// The uniform `Eco` of ecology.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct EcoUniform {
    n: u32,
    cell: f32,
    years: f32,
    seed: u32,
    rain: f32,
    snow_line: f32,
    weather: f32,
    _pad: f32,
}

/// The climate a forest lives in, besides the simulated weather.
#[derive(Clone, Copy, Debug)]
pub struct Climate {
    /// Yearly precipitation (mm).
    pub rain: f32,
    /// Altitude above which snow lies all year (m).
    pub snow_line: f32,
}

pub struct Forest {
    /// Cells a side, and their edge (m).
    pub n: u32,
    pub cell: f64,
    /// Per cell: species, height (m), vigour, wetness (ecology.wgsl).
    pub state: wgpu::Buffer,
    eco: EcoUniform,
    eco_buffer: wgpu::Buffer,
    ecology: Kernel,
    canopy: Kernel,
    ecology_group: wgpu::BindGroup,
    canopy_group: wgpu::BindGroup,
    columns: [u32; 3],
}

impl Forest {
    pub fn new(gpu: &Gpu, atmosphere: &Atmosphere, terrain: &Terrain, placement: &Placement) -> Forest {
        let n = (placement.side / CELL).round() as u32;
        let cell = placement.side / n as f64;
        // Each cell's altitude, slope, and how squarely it faces south (0 when flat).
        let (ex, ey) = placement.axes();
        let north = [ex[1], ey[1]];
        let mut site = vec![0.0f32; 4 * (n * n) as usize];
        let h = 0.5 * cell;
        for j in 0..n {
            for i in 0..n {
                let (x, y) = ((i as f64 + 0.5) * cell, (j as f64 + 0.5) * cell);
                let z = terrain.near.height(x, y);
                let gx = (terrain.near.height(x + h, y) - terrain.near.height(x - h, y)) / cell;
                let gy = (terrain.near.height(x, y + h) - terrain.near.height(x, y - h)) / cell;
                let slope = gx.hypot(gy);
                // Ground rising to the north faces south.
                let south = if slope > 1e-6 { (gx * north[0] + gy * north[1]) / slope * (slope / 0.3).min(1.0) } else { 0.0 };
                let c = 4 * (j * n + i) as usize;
                site[c..c + 4].copy_from_slice(&[z as f32, slope as f32, south as f32, 0.0]);
            }
        }
        let site = gpu.buffer_init("site", bytemuck::cast_slice(&site), crate::gpu::STORAGE);
        let state = gpu.words("forest", 4 * (n * n) as usize);
        let eco = EcoUniform { n, cell: cell as f32, ..Default::default() };
        let eco_buffer = gpu.uniform("eco", &eco);
        use Slot::*;
        let src = shaders::ecology();
        let ecology = Kernel::new(gpu, &src, "ecology", &[Uniform, Uniform, Read, Uniform, Read, Read, ReadWrite], [64, 1, 1]);
        let canopy = Kernel::new(gpu, &src, "canopy", &[Uniform, Skip, Skip, Uniform, Skip, Skip, ReadWrite, ReadWrite], [8, 8, 1]);
        let a = atmosphere;
        let ecology_group = ecology.bind(gpu, &[whole(&a.grid_buffer), whole(&a.layers_buffer), whole(&a.floors), whole(&eco_buffer), whole(&site), whole(&a.ground), whole(&state)]);
        let canopy_group = canopy.bind(gpu, &[whole(&a.grid_buffer), whole(&eco_buffer), whole(&state), whole(&a.cover)]);
        Forest { n, cell, state, eco, eco_buffer, ecology, canopy, ecology_group, canopy_group, columns: [a.n[0], a.n[1], 1] }
    }

    /// Records `years` of the forest's life in `climate` and, if `weather`, the atmosphere's
    /// weather, then the cover it gives the atmosphere. Writes the uniform: one call per
    /// submission.
    pub fn live(&mut self, gpu: &Gpu, pass: &mut wgpu::ComputePass, years: f32, climate: Climate, weather: bool) {
        self.eco.years = years;
        self.eco.seed = self.eco.seed.wrapping_add(1);
        self.eco.rain = climate.rain;
        self.eco.snow_line = climate.snow_line;
        self.eco.weather = if weather { 1.0 } else { 0.0 };
        gpu.queue.write_buffer(&self.eco_buffer, 0, bytemuck::bytes_of(&self.eco));
        self.ecology.run(pass, &self.ecology_group, [self.n * self.n, 1, 1]);
        self.canopy.run(pass, &self.canopy_group, self.columns);
    }

    /// Clears the ground and grows a forest anew in `climate`, for four centuries.
    pub fn regrow(&mut self, gpu: &Gpu, climate: Climate) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.state, 0, None);
        gpu.queue.submit([encoder.finish()]);
        for _ in 0..SPINUP {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            self.live(gpu, &mut encoder.begin_compute_pass(&Default::default()), 2.0, climate, false);
            gpu.queue.submit([encoder.finish()]);
        }
    }
}
