//! profile: times the atmosphere's step and its parts natively, headless, with no drawing.
//!
//! cargo run --release --bin profile -- [cells along an edge, default 300]
//!
//! PRE, POST and BOTTOM set the multigrid's sweeps, to weigh their cost.

use clouds::atmosphere::{Atmosphere, Setup};
use clouds::gpu::Gpu;
use clouds::sounding::Sounding;
use clouds::terrain::{ALPS, Dem, MATTERHORN, Placement, Terrain};
use std::time::Instant;

/// Milliseconds per run of `record`, each run its own submission, after all have finished.
fn time(gpu: &Gpu, runs: u32, mut record: impl FnMut(&mut wgpu::ComputePass)) -> f64 {
    let t = Instant::now();
    for _ in 0..runs {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            record(&mut pass);
        }
        gpu.queue.submit([encoder.finish()]);
    }
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    t.elapsed().as_secs_f64() * 1000.0 / runs as f64
}

fn main() {
    let edge: u32 = std::env::args().nth(1).map(|a| a.parse().unwrap()).unwrap_or(300);
    let side = 15000.0;
    let d = side / edge as f64;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let gpu = pollster::block_on(Gpu::new(&instance, None)).unwrap();
    let placement = Placement { side, wind_from: 270.0 };
    let terrain = Terrain::new(&Dem::parse(MATTERHORN), &Dem::parse(ALPS), &placement, edge as usize, edge as usize, d);
    let floors = terrain.floors(edge as usize, d);
    let setup = Setup { n: [edge; 3], d, dt: d / 25.0, z0: terrain.z0, floors, sounding: Sounding::default() };
    let mut atm = Atmosphere::new(&gpu, &setup);
    for (name, field) in [("PRE", &mut atm.pressure.pre), ("POST", &mut atm.pressure.post), ("BOTTOM", &mut atm.pressure.bottom)] {
        if let Ok(v) = std::env::var(name) {
            *field = v.parse().unwrap();
        }
    }
    let runs = 200;
    time(&gpu, runs, |p| atm.step(p));
    let step = time(&gpu, runs, |p| atm.step(p));
    let vcycle = time(&gpu, runs, |p| atm.pressure.vcycle(p));
    let residual = time(&gpu, runs, |p| atm.pressure.residual(p));
    let vcycles = atm.vcycles;
    atm.vcycles = 0;
    let bare = time(&gpu, runs, |p| atm.step(p));
    println!(
        "{edge}³: step {step:.2} ms ({:.3} ms per million cells): {vcycles} V-cycle of {vcycle:.2} ms, the rest {bare:.2} ms; a residual pass {residual:.2} ms",
        step / (edge as f64).powi(3) * 1e6
    );
}
