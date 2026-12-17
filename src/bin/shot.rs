//! shot: runs the world natively for a while and saves what the page would show as a PNG.
//!
//! cargo run --release --bin shot -- OUT.png [cells along an edge, 300] [steps, 600]
//!     [view: aerial, zermatt, cervinia, lee or above] [local solar time at the start, 10.5]
//!     [width, 1280] [height, 720]
//!
//! SOUNDING=humidity=0.7,moist_top=4000 sets fields of the upstream sounding.

use clouds::app::{App, Recipe};
use clouds::gpu::Gpu;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args.get(1).cloned().unwrap_or("shot.png".into());
    let arg = |i: usize, default: f64| args.get(i).map(|a| a.parse().unwrap()).unwrap_or(default);
    let edge = arg(2, 300.0) as u32;
    let steps = arg(3, 600.0) as u32;
    let view = args.get(4).cloned().unwrap_or("aerial".into());
    let size = [arg(6, 1280.0) as u32, arg(7, 720.0) as u32];
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let gpu = pollster::block_on(Gpu::new(&instance, None)).unwrap();
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut recipe = Recipe { edge, ..Recipe::default() };
    for pair in std::env::var("SOUNDING").unwrap_or_default().split(',').filter(|p| !p.is_empty()) {
        let (key, value) = pair.split_once('=').expect("SOUNDING takes key=value pairs");
        let value: f64 = value.parse().unwrap();
        let s = &mut recipe.sounding;
        match key {
            "theta_sea" => s.theta_sea = value,
            "n_troposphere" => s.n_troposphere = value,
            "humidity" => s.humidity = value,
            "moist_top" => s.moist_top = value,
            "wind" => s.wind = value,
            "shear" => s.shear = value,
            _ => panic!("no sounding field {key}"),
        }
    }
    let mut app = App::new(&gpu, recipe, format);
    app.start_hour = arg(5, app.start_hour);
    app.view(&view);
    app.steps_per_frame = 10;
    let started = std::time::Instant::now();
    for _ in 0..steps.div_ceil(10) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        app.advance(&gpu, &mut encoder);
        gpu.queue.submit([encoder.finish()]);
    }
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let stepped = started.elapsed();
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shot"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let target_view = target.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    app.draw(&gpu, &mut encoder, &target_view, size);
    let row = size[0] * 4;
    let staging = gpu.buffer("staging", (row * size[1]) as u64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &staging, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(size[1]) } },
        wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
    );
    gpu.queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let pixels = slice.get_mapped_range().unwrap().to_vec();
    let file = std::fs::File::create(&out).unwrap();
    let mut png = png::Encoder::new(std::io::BufWriter::new(file), size[0], size[1]);
    png.set_color(png::ColorType::Rgba);
    png.write_header().unwrap().write_image_data(&pixels).unwrap();
    census(&gpu, &app);
    println!("{} trees drawn", app.renderer.trees.drawn(&gpu));
    let t = app.atmosphere.grid.time;
    println!("{out}: {edge}³, {steps} steps in {:.1} s, {:.0} min simulated, {:.2} h", stepped.as_secs_f64(), t / 60.0, app.clock());
}

/// Prints the forest's stands per species: how many, their mean height, the altitudes they
/// span.
fn census(gpu: &Gpu, app: &App) {
    let f = &app.forest;
    let bytes = 16 * (f.n * f.n) as u64;
    let staging = gpu.buffer("census", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&f.state, 0, &staging, 0, bytes);
    gpu.queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let state: Vec<f32> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
    let names = ["spruce", "larch", "arolla", "scrub"];
    for (k, name) in names.iter().enumerate() {
        let (mut count, mut height, mut lo, mut hi) = (0usize, 0.0f64, f64::INFINITY, f64::NEG_INFINITY);
        for c in 0..(f.n * f.n) as usize {
            if (state[4 * c] + 0.5) as usize == k + 1 {
                let (i, j) = (c % f.n as usize, c / f.n as usize);
                let z = app.terrain.near.height((i as f64 + 0.5) * f.cell, (j as f64 + 0.5) * f.cell);
                count += 1;
                height += state[4 * c + 1] as f64;
                lo = lo.min(z);
                hi = hi.max(z);
            }
        }
        if count > 0 {
            println!("{name:>7}: {count:>7} stands, {:>5.1} m tall on average, {lo:.0} .. {hi:.0} m", height / count as f64);
        } else {
            println!("{name:>7}: none");
        }
    }
}
