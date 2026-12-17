//! app: one running world, whatever draws it: its box, air, clock, sun and camera.
//!
//! The page (web.rs) and the screenshot tool (bin/shot.rs) both hold an [`App`]: it builds
//! the box from the Matterhorn's elevation model turned to the wind, steps the atmosphere a
//! few times per frame and the forest with it, keeps the clock that moves the sun, and draws.

use crate::atmosphere::{Atmosphere, Setup};
use crate::forest::{self, Climate, Forest};
use crate::gpu::Gpu;
use crate::render::camera::Camera;
use crate::render::{Renderer, View, sun};
use crate::sounding::Sounding;
use crate::terrain::{ALPS, Dem, MATTERHORN, Placement, Terrain};
use glam::Vec3;

/// Side of the box (m): 15 km, the whole troposphere and the mountains around the Matterhorn.
pub const SIDE: f64 = 15000.0;
/// The Matterhorn's latitude, for the sun.
pub const LATITUDE: f64 = 45.976;

/// What a world is made of; changing any of these builds a new one.
#[derive(Clone, Copy, Debug)]
pub struct Recipe {
    /// Cells along each edge of the box: 300 makes 300³, a thousand times 2013's 30³.
    pub edge: u32,
    /// Direction the wind blows from, degrees clockwise from north.
    pub wind_from: f64,
    pub sounding: Sounding,
}

impl Default for Recipe {
    fn default() -> Self {
        Recipe { edge: 300, wind_from: 270.0, sounding: Sounding::default() }
    }
}

/// The largest edge, from a list of the pleasant ones, whose buffers the device can hold.
pub fn largest_edge(limits: &wgpu::Limits) -> u32 {
    let room = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size);
    [300, 256, 200, 160, 128, 100].into_iter().find(|&e: &u32| 16 * (e as u64).pow(3) <= room).unwrap_or(64)
}

pub struct App {
    pub recipe: Recipe,
    pub placement: Placement,
    pub terrain: Terrain,
    pub setup: Setup,
    pub atmosphere: Atmosphere,
    pub forest: Forest,
    /// The climate of the sounding, which the forest lives in.
    pub climate: Climate,
    pub renderer: Renderer,
    pub camera: Camera,
    /// Day of the year and local solar time (hours) at simulated time 0.
    pub day: f64,
    pub start_hour: f64,
    /// Steps per frame; 0 pauses.
    pub steps_per_frame: u32,
    pub exposure: f32,
}

/// Altitude (m) of the 0 °C level of the sounding.
fn freezing_level(setup: &Setup) -> f64 {
    let layers = setup.sounding.layers(0.0, 50.0, 300, 1.0, 1.0);
    let k = layers.iter().position(|l| l.t < 273.15).unwrap_or(layers.len() - 1);
    (k as f64 + 0.5) * 50.0
}

/// The climate of the sounding: snow lasts the year 300 m above the summer's freezing level;
/// a year brings 1300 mm of precipitation times the relative humidity, 700 mm by default, a
/// little more than falls on Zermatt.
fn climate(setup: &Setup) -> Climate {
    Climate { rain: (1300.0 * setup.sounding.humidity) as f32, snow_line: (freezing_level(setup) + 300.0).clamp(2400.0, 4300.0) as f32 }
}

impl App {
    pub fn new(gpu: &Gpu, recipe: Recipe, format: wgpu::TextureFormat) -> App {
        let placement = Placement { side: SIDE, wind_from: recipe.wind_from };
        let n = recipe.edge as usize;
        let d = SIDE / n as f64;
        let terrain = Terrain::new(&Dem::parse(MATTERHORN), &Dem::parse(ALPS), &placement, n, n, d);
        // Semi-Lagrangian transport is stable at any Courant number; a step of d / (25 m/s)
        // keeps it near one in the strongest wind.
        let setup = Setup { n: [recipe.edge; 3], d, dt: d / 25.0, z0: terrain.z0, floors: terrain.floors(n, d), sounding: recipe.sounding };
        let atmosphere = Atmosphere::new(gpu, &setup);
        let mut forest = Forest::new(gpu, &atmosphere, &terrain, &placement);
        let climate = climate(&setup);
        forest.regrow(gpu, climate);
        let mut renderer = Renderer::new(gpu, &atmosphere, &terrain, format);
        let (ex, ey) = placement.axes();
        renderer.attach_forest(gpu, &atmosphere, &forest, [ex[1] as f32, ey[1] as f32]);
        let mut app = App {
            recipe,
            placement,
            terrain,
            setup,
            atmosphere,
            forest,
            climate,
            renderer,
            camera: Camera { target: Vec3::ZERO, yaw: 0.0, pitch: 0.3, distance: 20000.0, fov: 0.75 },
            day: 202.0,
            start_hour: 10.5,
            steps_per_frame: 1,
            exposure: 1.0,
        };
        app.view("aerial");
        app
    }

    /// Local solar time now (hours, wrapping at 24).
    pub fn clock(&self) -> f64 {
        (self.start_hour + self.atmosphere.grid.time as f64 / 3600.0).rem_euclid(24.0)
    }

    /// Unit vector toward the sun in the box's frame.
    pub fn sun(&self) -> Vec3 {
        let [e, n, u] = sun::direction(self.day, self.clock(), LATITUDE);
        let (ex, ey) = self.placement.axes();
        Vec3::new((e * ex[0] + n * ex[1]) as f32, (e * ey[0] + n * ey[1]) as f32, u as f32).normalize()
    }

    /// The camera of a named view: from `azimuth` degrees (clockwise from north, as seen from
    /// the summit), `elevation` degrees up, `distance` metres away, looking at a point
    /// `ahead` metres downwind of the summit at altitude `z`.
    fn look(&mut self, azimuth: f64, elevation: f64, distance: f64, ahead: f64, z: f64) {
        let summit = self.placement.unmap(0.0, 0.0);
        let (ex, ey) = self.placement.axes();
        let a = azimuth.to_radians();
        let (east, north) = (a.sin(), a.cos());
        let (x, y) = (east * ex[0] + north * ex[1], east * ey[0] + north * ey[1]);
        self.camera.target = Vec3::new((summit[0] + ahead) as f32, summit[1] as f32, z as f32);
        self.camera.yaw = y.atan2(x) as f32;
        self.camera.pitch = (elevation as f32).to_radians();
        self.camera.distance = distance as f32;
    }

    pub fn view(&mut self, name: &str) {
        match name {
            "zermatt" => self.look(35.0, 4.0, 9000.0, 0.0, 3600.0),
            "cervinia" => self.look(195.0, 6.0, 10000.0, 0.0, 3400.0),
            "lee" => self.look(95.0, 12.0, 14000.0, 2500.0, 4200.0),
            "above" => self.look(150.0, 70.0, 26000.0, 1500.0, 3000.0),
            "forest" => self.look(50.0, -10.0, 7500.0, 0.0, 3800.0),
            _ => self.look(150.0, 22.0, 24000.0, 1500.0, 3800.0),
        }
    }

    /// Keeps the eye above the ground.
    pub fn clamp_camera(&mut self) {
        for _ in 0..8 {
            let eye = self.camera.eye();
            let floor = self.terrain.height(eye.x as f64, eye.y as f64) as f32 + 60.0;
            if eye.z >= floor {
                break;
            }
            self.camera.pitch += 0.02;
        }
    }

    /// A new upstream sounding, live: the new air flows in from upwind.
    pub fn set_sounding(&mut self, gpu: &Gpu, sounding: Sounding) {
        self.recipe.sounding = sounding;
        self.setup.sounding = sounding;
        self.climate = climate(&self.setup);
        self.atmosphere.set_sounding(gpu, &self.setup);
    }

    pub fn restart(&mut self, gpu: &Gpu) {
        self.atmosphere.rest(gpu);
        self.forest.regrow(gpu, self.climate);
        self.renderer.stale_bricks = true;
    }

    /// Records this frame's steps of the atmosphere.
    pub fn advance(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder) {
        if self.steps_per_frame == 0 {
            return;
        }
        self.atmosphere.grid.sun = {
            let s = self.sun();
            [s.x, s.y, s.z, 0.0]
        };
        self.atmosphere.grid.heat = 120.0;
        self.atmosphere.upload(gpu);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for _ in 0..self.steps_per_frame {
            self.atmosphere.step(&mut pass);
        }
        let years = (self.steps_per_frame as f64 * self.setup.dt / forest::YEAR) as f32;
        self.forest.live(gpu, &mut pass, years, self.climate, true);
        self.renderer.stale_bricks = true;
    }

    pub fn draw(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, size: [u32; 2]) {
        let view = View {
            camera: self.camera,
            sun: self.sun(),
            exposure: self.exposure,
            snow_line: self.climate.snow_line,
            rain: self.climate.rain,
            time: self.atmosphere.grid.time,
        };
        self.renderer.render(gpu, &self.atmosphere, &view, encoder, target, size);
    }
}
