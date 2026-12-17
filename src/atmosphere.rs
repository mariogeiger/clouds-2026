//! atmosphere: the moist air over the terrain, stepped on the GPU.
//!
//! The state is the wind on the faces of a staggered grid (u, v, w) and, at cell centres, the
//! liquid-water potential temperature θl, total water qt, precipitation qr and the temperature
//! T found with them, packed as one vec4 per cell. A step (shaders/*.wgsl):
//!
//! 1. advect_air: θl, qt, qr carried semi-Lagrangian by the wind, qr also falling, then the
//!    microphysics: condensation by saturation adjustment, Kessler rain, evaporation, the
//!    ground's heat, the forest's breath and the precipitation that reaches the ground;
//! 2. advect_u, advect_v, advect_w: the wind carried by itself, buoyancy, drag, sponges;
//! 3. divergence, a V-cycle of the pressure multigrid, project: the wind made to conserve
//!    mass in the anelastic sense, ∇·(ρ0 u) = 0, and centred for the next step's transport.
//!
//! The air lives in two buffers that take turns: each step reads one and writes the other.
//! The wind carried in step 2 waits for its projection in `moved`, its three components back
//! to back.

use crate::gpu::{Gpu, Kernel, STORAGE, Slot, whole};
use crate::pressure::{Multigrid, checkered_len};
use crate::shaders;
use crate::sounding::{Layer, Sounding};

/// The uniform `Grid` of common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GridUniform {
    pub n: [u32; 3],
    pub step: u32,
    pub d: f32,
    pub dt: f32,
    pub z0: f32,
    pub time: f32,
    pub sponge: f32,
    pub sponge_rate: f32,
    pub drag: f32,
    pub heat: f32,
    pub sun: [f32; 4],
}

pub const MAX_LAYERS: usize = 512;

/// The box, its terrain and its air, before it lives on the GPU.
pub struct Setup {
    /// Cells along x (downwind), y, z.
    pub n: [u32; 3],
    /// Edge of a cell (m) and time step (s).
    pub d: f64,
    pub dt: f64,
    /// Altitude of the box floor (m), and rock cells of each column.
    pub z0: f64,
    pub floors: Vec<u32>,
    pub sounding: Sounding,
}

impl Setup {
    pub fn layers(&self) -> Vec<Layer> {
        let top_sponge = (0.25 * self.n[2] as f64 * self.d).min(4000.0);
        let mut l = self.sounding.layers(self.z0, self.d, self.n[2] as usize, top_sponge, 150.0);
        assert!(l.len() <= MAX_LAYERS, "at most {} layers", MAX_LAYERS - 1);
        l.resize(MAX_LAYERS, Layer::default());
        l
    }
}

struct Kernels {
    advect_air: Kernel,
    rest_air: Kernel,
    advect: [Kernel; 3],
    divergence: Kernel,
    project: Kernel,
    leftover: Kernel,
    rest: Kernel,
}

/// The groups of the kernels that touch the air, for each parity of the step.
struct Groups {
    advect_air: [wgpu::BindGroup; 2],
    rest_air: wgpu::BindGroup,
    advect: [[wgpu::BindGroup; 3]; 2],
    divergence: wgpu::BindGroup,
    project: wgpu::BindGroup,
    leftover: wgpu::BindGroup,
    rest: wgpu::BindGroup,
}

pub struct Atmosphere {
    pub n: [u32; 3],
    pub grid: GridUniform,
    pub grid_buffer: wgpu::Buffer,
    pub layers: Vec<Layer>,
    pub layers_buffer: wgpu::Buffer,
    pub floors: wgpu::Buffer,
    pub u: wgpu::Buffer,
    pub v: wgpu::Buffer,
    pub w: wgpu::Buffer,
    /// The air, in turns: `air[parity]` holds the current state.
    air: [wgpu::Buffer; 2],
    parity: usize,
    pub moved: wgpu::Buffer,
    /// The pressure's ψ and its source, colour by colour (shaders/checkered.wgsl).
    pub psi: wgpu::Buffer,
    pub rhs: wgpu::Buffer,
    /// Per column: rain and snow fallen (mm), precipitation now (mm/h), air temperature (K).
    pub ground: wgpu::Buffer,
    /// Per column: the share of the ground under the forest's crowns, which the forest writes.
    pub cover: wgpu::Buffer,
    /// Cloud, precipitation and liquid share, for the renderer (see microphysics.wgsl).
    pub density: wgpu::Texture,
    pub density_view: wgpu::TextureView,
    pub pressure: Multigrid,
    /// V-cycles per step. One suffices: ψ persists from step to step, so each step starts from
    /// the last one's solution, and what a cycle leaves unsolved is solved in the next step's,
    /// which projects the whole wind again; the transport, of quantities per unit mass along
    /// trajectories, does not feel the mass left over.
    pub vcycles: u32,
    k: Kernels,
    g: Groups,
}

const W: [u32; 3] = [16, 4, 4];

/// Byte sizes of u, v and w, and their offsets in `moved`, aligned for binding.
fn wind_layout(n: [u32; 3], align: u64) -> ([u64; 3], [u64; 3]) {
    let [x, y, z] = n.map(|a| a as u64);
    let sizes = [4 * (x + 1) * y * z, 4 * x * (y + 1) * z, 4 * x * y * (z + 1)];
    let o1 = sizes[0].next_multiple_of(align);
    let o2 = (o1 + sizes[1]).next_multiple_of(align);
    (sizes, [0, o1, o2])
}

impl Atmosphere {
    /// Bytes of GPU memory a box of `n` cells takes, roughly.
    pub fn footprint(n: [u32; 3]) -> u64 {
        let c = n.iter().map(|&a| a as u64).product::<u64>();
        // u v w, the air twice (vec4), moved (the wind), ψ, rhs, residual, density (rgba8), the
        // centred wind (rgba16f), multigrid levels.
        c * (12 + 2 * 16 + 12 + 4 * 3 + 4 + 8) + c * 4 * 5 / 7
    }

    pub fn new(gpu: &Gpu, setup: &Setup) -> Atmosphere {
        let n = setup.n;
        let [nx, ny, nz] = n.map(|a| a as usize);
        let cells = nx * ny * nz;
        let layers = setup.layers();
        let grid = GridUniform {
            n,
            step: 0,
            d: setup.d as f32,
            dt: setup.dt as f32,
            z0: setup.z0 as f32,
            time: 0.0,
            sponge: (1500.0 / setup.d).clamp(2.0, nx as f64 / 6.0) as f32,
            sponge_rate: 1.0 / 120.0,
            drag: 0.02,
            heat: 0.0,
            sun: [0.0, 0.0, 1.0, 0.0],
        };
        let grid_buffer = gpu.uniform("grid", &grid);
        let layers_buffer = gpu.buffer_init("layers", bytemuck::cast_slice(&layers), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let floors = gpu.buffer_init("floors", bytemuck::cast_slice(&setup.floors), STORAGE);
        let u = gpu.words("u", (nx + 1) * ny * nz);
        let v = gpu.words("v", nx * (ny + 1) * nz);
        let w = gpu.words("w", nx * ny * (nz + 1));
        let air = ["air", "air'"].map(|name| gpu.words(name, 4 * cells));
        let align = gpu.device.limits().min_storage_buffer_offset_alignment as u64;
        let (sizes, offsets) = wind_layout(n, align);
        let moved = gpu.words("moved", ((offsets[2] + sizes[2]) / 4) as usize);
        let psi = gpu.words("psi", checkered_len(n));
        let rhs = gpu.words("rhs", checkered_len(n));
        let ground = gpu.words("ground", 4 * nx * ny);
        let cover = gpu.words("cover", nx * ny);
        let density = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("density"),
            size: wgpu::Extent3d { width: n[0], height: n[1], depth_or_array_layers: n[2] },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let density_view = density.create_view(&Default::default());
        let centred = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("centred wind"),
            size: wgpu::Extent3d { width: n[0], height: n[1], depth_or_array_layers: n[2] },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let centred_view = centred.create_view(&Default::default());
        let trilinear = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("trilinear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        use Slot::*;
        let air_src = shaders::advect_air();
        let wind_src = shaders::advect_wind();
        let proj_src = shaders::project();
        let k = Kernels {
            advect_air: Kernel::new(
                gpu,
                &air_src,
                "advect_air",
                &[Uniform, Uniform, Read, Skip, Skip, Skip, Read, ReadWrite, Sampled3d, Sampler, ReadWrite, Write3d(wgpu::TextureFormat::Rgba8Unorm), Read],
                W,
            ),
            rest_air: Kernel::new(gpu, &air_src, "rest_air", &[Uniform, Uniform, Skip, Skip, Skip, Skip, Skip, ReadWrite], W),
            advect: ["advect_u", "advect_v", "advect_w"].map(|e| Kernel::new(gpu, &wind_src, e, &[Uniform, Uniform, Read, Read, Read, Read, Read, ReadWrite, Sampled3d, Sampler], W)),
            divergence: Kernel::new(gpu, &proj_src, "divergence", &[Uniform, Uniform, Read, Skip, Read, Read, Read, Skip, Skip, Skip, ReadWrite], W),
            project: Kernel::new(gpu, &proj_src, "project", &[Uniform, Uniform, Read, Read, Read, Read, Read, ReadWrite, ReadWrite, ReadWrite, Skip, Write3d(wgpu::TextureFormat::Rgba16Float)], W),
            leftover: Kernel::new(gpu, &proj_src, "leftover", &[Uniform, Uniform, Read, Skip, Skip, Skip, Skip, ReadWrite, ReadWrite, ReadWrite, ReadWrite], W),
            rest: Kernel::new(gpu, &proj_src, "rest", &[Uniform, Uniform, Read, Skip, Skip, Skip, Skip, ReadWrite, ReadWrite, ReadWrite, Skip, Write3d(wgpu::TextureFormat::Rgba16Float)], W),
        };

        let slice = |a: usize| {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &moved, offset: offsets[a], size: wgpu::BufferSize::new(sizes[a]) })
        };
        fn with<'a>(common: [&'a wgpu::Buffer; 3], extra: Vec<wgpu::BindingResource<'a>>) -> Vec<wgpu::BindingResource<'a>> {
            let mut r: Vec<_> = common.iter().map(|b| whole(b)).collect();
            r.extend(extra);
            r
        }
        let c3 = [&grid_buffer, &layers_buffer, &floors];
        let with = |extra| with(c3, extra);
        let centred = || wgpu::BindingResource::TextureView(&centred_view);
        let traced = || [centred(), wgpu::BindingResource::Sampler(&trilinear)];
        // At parity p the air is read from air[p] and written into air[1 − p], where the wind's
        // buoyancy finds it.
        let g = Groups {
            advect_air: [0, 1].map(|p| {
                let density = wgpu::BindingResource::TextureView(&density_view);
                k.advect_air.bind(gpu, &with([vec![whole(&air[p]), whole(&air[1 - p])], traced().into(), vec![whole(&ground), density, whole(&cover)]].concat()))
            }),
            rest_air: k.rest_air.bind(gpu, &[whole(&grid_buffer), whole(&layers_buffer), whole(&air[0])]),
            advect: [0, 1].map(|p| {
                [0, 1, 2].map(|a| k.advect[a].bind(gpu, &with([vec![whole(&u), whole(&v), whole(&w), whole(&air[1 - p]), slice(a)], traced().into()].concat())))
            }),
            divergence: k.divergence.bind(gpu, &with(vec![slice(0), slice(1), slice(2), whole(&rhs)])),
            project: k.project.bind(gpu, &with(vec![whole(&psi), slice(0), slice(1), slice(2), whole(&u), whole(&v), whole(&w), centred()])),
            leftover: k.leftover.bind(gpu, &with(vec![whole(&u), whole(&v), whole(&w), whole(&rhs)])),
            rest: k.rest.bind(gpu, &with(vec![whole(&u), whole(&v), whole(&w), centred()])),
        };

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let pressure = Multigrid::new(gpu, n, &psi, &rhs, [&grid_buffer, &layers_buffer, &floors], &mut encoder);
        gpu.queue.submit([encoder.finish()]);
        let mut atmosphere = Atmosphere {
            n,
            grid,
            grid_buffer,
            layers,
            layers_buffer,
            floors,
            u,
            v,
            w,
            air,
            parity: 0,
            moved,
            psi,
            rhs,
            ground,
            cover,
            density,
            density_view,
            pressure,
            vcycles: 1,
            k,
            g,
        };
        atmosphere.rest(gpu);
        atmosphere
    }

    fn size_faces(&self) -> [u32; 3] {
        self.n.map(|a| a + 1)
    }

    /// Back to the sounding at rest, then a first step whose projection, solved to
    /// convergence, makes its wind flow around the terrain.
    pub fn rest(&mut self, gpu: &Gpu) {
        self.grid.time = 0.0;
        self.grid.step = 0;
        self.upload(gpu);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.psi, 0, None);
        encoder.clear_buffer(&self.ground, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.k.rest.run(&mut pass, &self.g.rest, self.size_faces());
            self.parity = 0;
            self.k.rest_air.run(&mut pass, &self.g.rest_air, self.n);
            self.step_with(&mut pass, 10);
        }
        gpu.queue.submit([encoder.finish()]);
    }

    /// Writes the grid uniform: call before submitting steps that changed it.
    pub fn upload(&self, gpu: &Gpu) {
        gpu.queue.write_buffer(&self.grid_buffer, 0, bytemuck::bytes_of(&self.grid));
    }

    pub fn set_sounding(&mut self, gpu: &Gpu, setup: &Setup) {
        self.layers = setup.layers();
        gpu.queue.write_buffer(&self.layers_buffer, 0, bytemuck::cast_slice(&self.layers));
    }

    /// Records one step into `pass`. The grid uniform's time and step count are those of the
    /// last [`Atmosphere::upload`].
    pub fn step(&mut self, pass: &mut wgpu::ComputePass) {
        self.step_with(pass, self.vcycles);
    }

    fn step_with(&mut self, pass: &mut wgpu::ComputePass, vcycles: u32) {
        let k = &self.k;
        let g = &self.g;
        let p = self.parity;
        k.advect_air.run(pass, &g.advect_air[p], self.n);
        for a in 0..3 {
            k.advect[a].run(pass, &g.advect[p][a], self.size_faces());
        }
        k.divergence.run(pass, &g.divergence, self.n);
        for _ in 0..vcycles {
            self.pressure.vcycle(pass);
        }
        k.project.run(pass, &g.project, self.size_faces());
        self.parity = 1 - p;
        self.grid.time += self.grid.dt;
        self.grid.step += 1;
    }

    /// The current air: θl, qt, qr and T per cell.
    pub fn air(&self) -> &wgpu::Buffer {
        &self.air[self.parity]
    }

    /// Writes into `rhs` the mass each cell gains with the current wind (kg/m²/s per d²).
    pub fn leftover(&self, pass: &mut wgpu::ComputePass) {
        self.k.leftover.run(pass, &self.g.leftover, self.n);
    }

    /// The divergence of the current advected wind into `rhs`, for testing the solver alone.
    pub fn divergence(&self, pass: &mut wgpu::ComputePass) {
        self.k.divergence.run(pass, &self.g.divergence, self.n);
    }
}
