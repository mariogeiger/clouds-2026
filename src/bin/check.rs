//! check: steps the atmosphere natively, headless, and reports what it should conserve.
//!
//! cargo run --release --bin check -- [cells along an edge, default 150] [steps, default 100]
//!
//! Reports the multigrid's residual per V-cycle, the mass the projected wind still creates,
//! the time a step takes, and the cloud, precipitation and vertical wind that develop.

use clouds::atmosphere::{Atmosphere, Setup};
use clouds::gpu::Gpu;
use clouds::sounding::Sounding;
use clouds::terrain::{ALPS, Dem, MATTERHORN, Placement, Terrain};
use clouds::thermo;
use std::time::Instant;

fn read(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<f32> {
    let staging = gpu.buffer("staging", buffer.size(), wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    gpu.queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec()
}

fn norm(x: &[f32]) -> f64 {
    x.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let edge: u32 = args.get(1).map(|a| a.parse().unwrap()).unwrap_or(150);
    let steps: u32 = args.get(2).map(|a| a.parse().unwrap()).unwrap_or(100);
    let side = 15000.0;
    let d = side / edge as f64;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let gpu = pollster::block_on(Gpu::new(&instance, None)).unwrap();
    println!("{:?}", gpu.adapter.get_info().name);

    let placement = Placement { side, wind_from: 270.0 };
    let n = [edge, edge, edge];
    let terrain = Terrain::new(&Dem::parse(MATTERHORN), &Dem::parse(ALPS), &placement, edge as usize, edge as usize, d);
    let flat = std::env::var("FLAT").is_ok();
    let floors = if flat { vec![0; (edge * edge) as usize] } else { terrain.floors(edge as usize, d) };
    let mut sounding = Sounding::default();
    if let Ok(h) = std::env::var("HUMIDITY") {
        sounding.humidity = h.parse().unwrap();
    }
    let setup = Setup { n, d, dt: d / 25.0, z0: terrain.z0, floors, sounding };
    println!("{edge}³ cells of {d} m, floor at {} m, dt {} s", setup.z0, setup.dt);
    let t = Instant::now();
    let mut atm = Atmosphere::new(&gpu, &setup);
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    for (name, field) in [("PRE", &mut atm.pressure.pre), ("POST", &mut atm.pressure.post), ("BOTTOM", &mut atm.pressure.bottom)] {
        if let Ok(v) = std::env::var(name) {
            *field = v.parse().unwrap();
        }
    }
    println!("set up in {:.2} s; multigrid levels {:?}", t.elapsed().as_secs_f64(), atm.pressure.dims());

    // The solver alone: residual after each V-cycle on the resting wind's divergence.
    {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&atm.psi, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            atm.divergence(&mut pass);
            atm.pressure.residual(&mut pass);
        }
        gpu.queue.submit([encoder.finish()]);
        let r0 = norm(&read(&gpu, &atm.pressure.residual_out));
        print!("V-cycle residuals (relative):");
        for _ in 0..8 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                atm.pressure.vcycle(&mut pass);
                atm.pressure.residual(&mut pass);
            }
            gpu.queue.submit([encoder.finish()]);
            print!(" {:.1e}", norm(&read(&gpu, &atm.pressure.residual_out)) / r0);
        }
        println!();
    }
    atm.rest(&gpu);
    if let Ok(v) = std::env::var("VCYCLES") {
        atm.vcycles = v.parse().unwrap();
    }

    let report = |atm: &Atmosphere| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            atm.leftover(&mut pass);
        }
        gpu.queue.submit([encoder.finish()]);
        let left = read(&gpu, &atm.rhs);
        let flux = atm.layers[0].rho as f64 * atm.layers[atm.n[2] as usize / 2].u as f64;
        let max_left = left.iter().fold(0.0f64, |m, &a| m.max(a.abs() as f64)) / flux;
        let air = read(&gpu, atm.air());
        let w = read(&gpu, &atm.w);
        let (mut cloud, mut rain, mut cloudy) = (0.0, 0.0, 0usize);
        let cell = d * d * d;
        let [nx, ny, nz] = atm.n.map(|a| a as usize);
        for k in 0..nz {
            let l = &atm.layers[k];
            for c in 0..nx * ny {
                let a = &air[4 * (k * nx * ny + c)..][..4];
                let (thl, qt, qr) = (a[0] as f64, a[1] as f64, a[2] as f64);
                let tl = thl * l.exner as f64;
                let qs = thermo::saturation_mixing_ratio(a[3] as f64, l.p as f64);
                let _ = tl;
                let qc = (qt - qs).max(0.0);
                if qc > 1e-5 {
                    cloudy += 1;
                }
                cloud += qc * l.rho as f64 * cell;
                rain += qr.max(0.0) * l.rho as f64 * cell;
            }
        }
        let wmax = w.iter().fold(0.0f32, |m, &a| m.max(a.abs()));
        let qrmax = air.chunks(4).fold(0.0f32, |m, a| m.max(a[2]));
        let ground = read(&gpu, &atm.ground);
        let pmax = ground.chunks(4).fold(0.0f32, |m, g| m.max(g[2]));
        let pmean = ground.chunks(4).map(|g| g[2] as f64).sum::<f64>() / (ground.len() / 4) as f64;
        print!("qr ≤ {:.1} g/kg, precipitation ≤ {:.0} mm/h (mean {:.1}); ", qrmax * 1000.0, pmax, pmean);
        println!(
            "t = {:6.0} s: mass left {:.1e} of ρU, cloud {:.2e} t in {} cells, precipitation {:.2e} t, |w| ≤ {:.1} m/s",
            atm.grid.time, max_left, cloud / 1000.0, cloudy, rain / 1000.0, wmax
        );
    };
    report(&atm);
    let t = Instant::now();
    let chunk = 20;
    for s in 0..steps {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        atm.upload(&gpu);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            atm.step(&mut pass);
        }
        gpu.queue.submit([encoder.finish()]);
        if (s + 1) % chunk == 0 {
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let per = t.elapsed().as_secs_f64() / (s + 1) as f64;
            print!("{:.1} ms/step  ", per * 1000.0);
            report(&atm);
        }
    }
}
