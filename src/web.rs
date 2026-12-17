//! web: the page's handle on the world, through WebGPU on a canvas.
//!
//! web/main.js creates a [`Clouds`] on the page's canvas, times its steps with
//! [`Clouds::advance`] to choose the grid, calls [`Clouds::frame`] every animation frame, and
//! forwards the pointer and the controls. Everything else is the App's.

use crate::app::{App, Recipe, largest_edge};
use crate::gpu::Gpu;
use std::cell::RefCell;
use std::collections::VecDeque;
use wasm_bindgen::prelude::*;

thread_local! {
    /// The resolve functions of the Promises [`Clouds::advance`] returned, oldest first: the
    /// queue calls back once for each, in the order they were made.
    static FINISHED: RefCell<VecDeque<js_sys::Function>> = const { RefCell::new(VecDeque::new()) };
}

#[wasm_bindgen]
pub struct Clouds {
    gpu: Gpu,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    app: App,
    frames: u32,
}

#[wasm_bindgen]
impl Clouds {
    /// The world on `canvas` with `edge` cells along each side of the box (0: the most the
    /// device holds, at most 300) and the wind blowing from `wind_from` degrees.
    pub async fn create(canvas: web_sys::HtmlCanvasElement, edge: u32, wind_from: f64) -> Result<Clouds, JsError> {
        console_error_panic_hook::set_once();
        let (width, height) = (canvas.width().max(1), canvas.height().max(1));
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::BROWSER_WEBGPU, ..wgpu::InstanceDescriptor::new_without_display_handle() });
        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(|e| JsError::new(&format!("no WebGPU canvas: {e}")))?;
        let gpu = Gpu::new(&instance, Some(&surface)).await.map_err(|e| JsError::new(&e))?;
        let caps = surface.get_capabilities(&gpu.adapter);
        let format = caps.formats.iter().copied().find(|f| f.remove_srgb_suffix() == *f).unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&gpu.device, &config);
        let largest = largest_edge(&gpu.device.limits());
        let edge = if edge == 0 { largest } else { edge.clamp(8, largest) };
        let recipe = Recipe { edge, wind_from, ..Recipe::default() };
        let app = App::new(&gpu, recipe, format);
        Ok(Clouds { gpu, surface, config, app, frames: 0 })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 && (width, height) != (self.config.width, self.config.height) {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.gpu.device, &self.config);
        }
    }

    /// Steps the world and draws it.
    pub fn frame(&mut self) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            _ => {
                self.surface.configure(&self.gpu.device, &self.config);
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.app.advance(&self.gpu, &mut encoder);
        self.app.draw(&self.gpu, &mut encoder, &view, [self.config.width, self.config.height]);
        self.gpu.queue.submit([encoder.finish()]);
        self.gpu.queue.present(frame);
        self.frames += 1;
    }

    /// Advances the world by `frames` frames' steps, drawing nothing. The Promise resolves once
    /// the GPU has finished them, so that the page can time what a frame's steps cost here.
    pub fn advance(&mut self, frames: u32) -> js_sys::Promise {
        for _ in 0..frames {
            let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
            self.app.advance(&self.gpu, &mut encoder);
            self.gpu.queue.submit([encoder.finish()]);
        }
        let promise = js_sys::Promise::new(&mut |resolve, _| FINISHED.with(|f| f.borrow_mut().push_back(resolve)));
        self.gpu.queue.on_submitted_work_done(|| {
            if let Some(resolve) = FINISHED.with(|f| f.borrow_mut().pop_front()) {
                let _ = resolve.call0(&JsValue::NULL);
            }
        });
        promise
    }

    /// Drags of (dx, dy) in fractions of the canvas: turning about the target, or moving it.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.app.camera.orbit(dx, dy);
        self.app.clamp_camera();
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        self.app.camera.pan(dx, dy);
        self.app.clamp_camera();
    }

    pub fn zoom(&mut self, factor: f32) {
        self.app.camera.zoom(factor);
        self.app.clamp_camera();
    }

    pub fn view(&mut self, name: &str) {
        self.app.view(name);
        self.app.clamp_camera();
    }

    /// Sets a control: "speed" (steps per frame), "hour" (local solar time now), "humidity"
    /// (0–1), "wind" (m/s at 2000 m), "temperature" (sea-level potential temperature, °C),
    /// "exposure".
    pub fn set(&mut self, key: &str, value: f64) {
        let app = &mut self.app;
        let mut sounding = app.recipe.sounding;
        match key {
            "speed" => app.steps_per_frame = value.max(0.0) as u32,
            "hour" => app.start_hour = value - app.atmosphere.grid.time as f64 / 3600.0,
            "exposure" => app.exposure = value as f32,
            "humidity" => sounding.humidity = value.clamp(0.0, 1.0),
            "wind" => sounding.wind = value.max(0.0),
            "temperature" => sounding.theta_sea = value + 273.15,
            _ => {}
        }
        if sounding != app.recipe.sounding {
            app.set_sounding(&self.gpu, sounding);
        }
    }

    pub fn restart(&mut self) {
        self.app.restart(&self.gpu);
    }

    /// The world's state for the page: a JSON object.
    pub fn status(&self) -> String {
        let a = &self.app;
        let g = &a.atmosphere.grid;
        let s = a.recipe.sounding;
        format!(
            "{{\"edge\":{},\"cells\":{},\"d\":{},\"dt\":{},\"time\":{},\"clock\":{},\"steps\":{},\"frames\":{},\"speed\":{},\"humidity\":{},\"wind\":{},\"temperature\":{},\"wind_from\":{},\"gpu\":\"{}\"}}",
            a.recipe.edge,
            (g.n[0] as u64) * (g.n[1] as u64) * (g.n[2] as u64),
            g.d,
            g.dt,
            g.time,
            a.clock(),
            g.step,
            self.frames,
            a.steps_per_frame,
            s.humidity,
            s.wind,
            s.theta_sea - 273.15,
            a.recipe.wind_from,
            self.gpu.adapter.get_info().name.replace('"', "'"),
        )
    }
}
