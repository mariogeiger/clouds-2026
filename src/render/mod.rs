//! render: the scene drawn from the atmosphere's state, into any colour target.
//!
//! Per frame: the sky-view table and the scene's light (sky.wgsl), the light volume and the
//! cloud bricks (light.wgsl), the trees in view (trees.rs), then three passes: the terrain,
//! the trees and the sky into a high-dynamic-range target with depth, the clouds ray marched
//! over it, and the tone mapping into the target given. Nothing here depends on a window: the web page and the native
//! screenshot tool draw alike.

pub mod camera;
pub mod sun;
pub mod trees;

use crate::atmosphere::Atmosphere;
use crate::forest::Forest;
use crate::gpu::{Gpu, Kernel, Slot, whole};
use crate::shaders;
use crate::terrain::{Heightmap, Terrain};
use camera::Camera;
use glam::Vec3;

/// The uniform `Frame` of frame.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameUniform {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub eye: [f32; 4],
    pub sun: [f32; 4],
    pub box_min: [f32; 4],
    pub box_max: [f32; 4],
    pub terrain: [f32; 4],
    pub land: [f32; 4],
    pub size: [f32; 4],
    pub air: [f32; 4],
    pub drift: [f32; 4],
    pub forest: [f32; 4],
    pub climate: [f32; 4],
}

/// What a frame shows besides the atmosphere's state.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub camera: Camera,
    /// Unit vector toward the sun, world frame.
    pub sun: Vec3,
    pub exposure: f32,
    /// Altitude above which snow lies all year (m).
    pub snow_line: f32,
    /// Yearly precipitation of the climate (mm), for the forest beyond the box.
    pub rain: f32,
    pub time: f32,
}

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

struct Targets {
    size: [u32; 2],
    hdr: wgpu::TextureView,
    depth: wgpu::TextureView,
    clouds_group: wgpu::BindGroup,
    tonemap_group: wgpu::BindGroup,
}

/// What the drawing passes' group 0 (scene.wgsl) binds, besides the atmosphere's state and
/// the forest.
struct Scene {
    frame: wgpu::Buffer,
    light: wgpu::Buffer,
    table: wgpu::TextureView,
    linear: wgpu::Sampler,
    heights: wgpu::TextureView,
    land: wgpu::TextureView,
    sunlight: wgpu::TextureView,
    bricks: wgpu::TextureView,
    billows: wgpu::TextureView,
    tiled: wgpu::Sampler,
}

impl Scene {
    fn group(&self, gpu: &Gpu, layout: &wgpu::BindGroupLayout, atmosphere: &Atmosphere, forest: &wgpu::Buffer) -> wgpu::BindGroup {
        use wgpu::BindingResource as R;
        let resources = [
            whole(&self.frame),
            whole(&self.light),
            R::TextureView(&self.table),
            R::Sampler(&self.linear),
            R::TextureView(&self.heights),
            R::TextureView(&atmosphere.density_view),
            R::TextureView(&self.sunlight),
            R::TextureView(&self.bricks),
            whole(&atmosphere.ground),
            whole(forest),
            R::TextureView(&self.land),
            R::TextureView(&self.billows),
            R::Sampler(&self.tiled),
        ];
        let entries: Vec<_> = resources.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("scene"), layout, entries: &entries })
    }
}

/// Side of the billows' tile (texels).
const BILLOWS: u32 = 128;

pub struct Renderer {
    format: wgpu::TextureFormat,
    frame: FrameUniform,
    scene: Scene,
    /// The near and far heightmaps: origin (x, y), spacing, samples a side.
    near: [f32; 4],
    far: [f32; 4],
    sky_table: Kernel,
    sky_light: Kernel,
    sky_table_group: wgpu::BindGroup,
    sky_light_group: wgpu::BindGroup,
    light_volume: Kernel,
    occupancy: Kernel,
    light_group: wgpu::BindGroup,
    sunlight_size: [u32; 3],
    bricks_size: [u32; 3],
    scene_layout: wgpu::BindGroupLayout,
    scene_group: wgpu::BindGroup,
    clouds_layout: wgpu::BindGroupLayout,
    tonemap_layout: wgpu::BindGroupLayout,
    terrain_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    clouds_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,
    pub trees: trees::Trees,
    targets: Option<Targets>,
    /// Frame's `forest`, and whether a live forest is attached.
    forest: [f32; 4],
    live_forest: bool,
    /// Steps of the atmosphere since the bricks were last computed.
    pub stale_bricks: bool,
}

fn texture(gpu: &Gpu, label: &str, size: [u32; 3], dimension: wgpu::TextureDimension, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: size[2] },
        mip_level_count: 1,
        sample_count: 1,
        dimension,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// A heightmap as an r32float texture, and its placement as frame.wgsl's `terrain` reads it.
fn heightmap(gpu: &Gpu, label: &str, map: &Heightmap) -> (wgpu::TextureView, [f32; 4]) {
    let n = map.n as u32;
    let heights = texture(gpu, label, [n, n, 1], wgpu::TextureDimension::D2, wgpu::TextureFormat::R32Float, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
    gpu.queue.write_texture(
        heights.as_image_copy(),
        bytemuck::cast_slice(&map.heights),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * n), rows_per_image: Some(n) },
        wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
    );
    (heights.create_view(&Default::default()), [map.origin[0] as f32, map.origin[1] as f32, map.spacing as f32, n as f32])
}

fn layout_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT, ty, count: None }
}

fn tex(dim: wgpu::TextureViewDimension, filterable: bool) -> wgpu::BindingType {
    wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: dim, multisampled: false }
}

fn buffer_ty(uniform: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: if uniform { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: true } },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

struct PipelineSpec<'a> {
    source: &'a str,
    vertex: &'a str,
    fragment: &'a str,
    layouts: &'a [&'a wgpu::BindGroupLayout],
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
    depth: Option<(bool, wgpu::CompareFunction)>,
}

fn pipeline(gpu: &Gpu, spec: PipelineSpec) -> wgpu::RenderPipeline {
    let device = &gpu.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(spec.vertex), source: wgpu::ShaderSource::Wgsl(spec.source.into()) });
    let layouts: Vec<Option<&wgpu::BindGroupLayout>> = spec.layouts.iter().map(|l| Some(*l)).collect();
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(spec.vertex), bind_group_layouts: &layouts, immediate_size: 0 });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(spec.vertex),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some(spec.vertex), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: spec.depth.map(|(write, compare)| wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(spec.fragment),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: spec.format, blend: spec.blend, write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Renderer {
    /// A renderer of `atmosphere` over `terrain` into targets of `format`.
    pub fn new(gpu: &Gpu, atmosphere: &Atmosphere, terrain: &Terrain, format: wgpu::TextureFormat) -> Renderer {
        let device = &gpu.device;
        let frame = FrameUniform::default();
        let frame_buffer = gpu.uniform("frame", &frame);
        let light_buffer = gpu.words("light", 12);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        use wgpu::TextureDimension::{D2, D3};
        use wgpu::TextureUsages as U;
        let table = texture(gpu, "sky table", [256, 128, 1], D2, HDR, U::STORAGE_BINDING | U::TEXTURE_BINDING);
        let table_view = table.create_view(&Default::default());
        let (heights_view, near) = heightmap(gpu, "heights", &terrain.near);
        let (land_view, far) = heightmap(gpu, "land", &terrain.far);
        let n = atmosphere.n;
        let sunlight_size = n.map(|a| a.div_ceil(2));
        let bricks_size = n.map(|a| a.div_ceil(8));
        let sunlight = texture(gpu, "sunlight", sunlight_size, D3, HDR, U::STORAGE_BINDING | U::TEXTURE_BINDING);
        let sunlight_view = sunlight.create_view(&Default::default());
        let bricks = texture(gpu, "bricks", bricks_size, D3, wgpu::TextureFormat::Rgba8Unorm, U::STORAGE_BINDING | U::TEXTURE_BINDING);
        let bricks_view = bricks.create_view(&Default::default());

        use Slot::*;
        let sky_src = shaders::sky_compute();
        let sky_table = Kernel::new(gpu, &sky_src, "sky_table", &[Uniform, Write2d(HDR)], [16, 16, 1]);
        let sky_light = Kernel::new(gpu, &sky_src, "sky_light", &[Uniform, Skip, Texture2d { filterable: true }, ReadWrite], [1, 1, 1]);
        let sky_table_group = sky_table.bind(gpu, &[whole(&frame_buffer), wgpu::BindingResource::TextureView(&table_view)]);
        let sky_light_group = sky_light.bind(gpu, &[whole(&frame_buffer), wgpu::BindingResource::TextureView(&table_view), whole(&light_buffer)]);
        let light_src = shaders::light();
        let light_slots = [Uniform, Sampled3d, Sampler, Texture2d { filterable: false }, Write3d(HDR), Write3d(wgpu::TextureFormat::Rgba8Unorm)];
        let light_volume = Kernel::new(gpu, &light_src, "light_volume", &light_slots[..5], [4, 4, 4]);
        let occupancy = Kernel::new(gpu, &light_src, "occupancy", &[Uniform, Sampled3d, Skip, Skip, Skip, Write3d(wgpu::TextureFormat::Rgba8Unorm)], [4, 4, 4]);
        let light_group = light_volume.bind(
            gpu,
            &[
                whole(&frame_buffer),
                wgpu::BindingResource::TextureView(&atmosphere.density_view),
                wgpu::BindingResource::Sampler(&sampler),
                wgpu::BindingResource::TextureView(&heights_view),
                wgpu::BindingResource::TextureView(&sunlight_view),
            ],
        );

        use wgpu::TextureViewDimension as V;
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene"),
            entries: &[
                layout_entry(0, buffer_ty(true)),
                layout_entry(1, buffer_ty(false)),
                layout_entry(2, tex(V::D2, true)),
                layout_entry(3, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                layout_entry(4, tex(V::D2, false)),
                layout_entry(5, tex(V::D3, true)),
                layout_entry(6, tex(V::D3, true)),
                layout_entry(7, tex(V::D3, true)),
                layout_entry(8, buffer_ty(false)),
                layout_entry(9, buffer_ty(false)),
                layout_entry(10, tex(V::D2, false)),
                layout_entry(11, tex(V::D3, true)),
                layout_entry(12, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let clouds_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clouds"),
            entries: &[layout_entry(0, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: V::D2, multisampled: false })],
        });
        let tonemap_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap"),
            entries: &[layout_entry(0, buffer_ty(true)), layout_entry(1, tex(V::D2, false))],
        });
        let forest = gpu.words("forest", 4);
        let billows = texture(gpu, "billows", [BILLOWS; 3], D3, wgpu::TextureFormat::Rgba8Unorm, U::STORAGE_BINDING | U::TEXTURE_BINDING);
        let billows_view = billows.create_view(&Default::default());
        {
            let noise = Kernel::new(gpu, &shaders::noise(), "billows", &[Write3d(wgpu::TextureFormat::Rgba8Unorm)], [4, 4, 4]);
            let group = noise.bind(gpu, &[wgpu::BindingResource::TextureView(&billows_view)]);
            let mut encoder = device.create_command_encoder(&Default::default());
            noise.run(&mut encoder.begin_compute_pass(&Default::default()), &group, [BILLOWS; 3]);
            gpu.queue.submit([encoder.finish()]);
        }
        let tiled = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tiled"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let scene = Scene {
            frame: frame_buffer,
            light: light_buffer,
            table: table_view,
            linear: sampler,
            heights: heights_view,
            land: land_view,
            sunlight: sunlight_view,
            bricks: bricks_view,
            billows: billows_view,
            tiled,
        };
        let scene_group = scene.group(gpu, &scene_layout, atmosphere, &forest);
        let trees = trees::Trees::new(gpu, &scene_layout, &trees::Inputs { frame: &scene.frame, heights: &scene.heights }, &forest);

        let terrain_src = shaders::terrain();
        let sky_src = shaders::sky_draw();
        let clouds_src = shaders::clouds();
        let tonemap_src = shaders::tonemap();
        let terrain_pipeline = pipeline(gpu, PipelineSpec {
            source: &terrain_src,
            vertex: "terrain_vertex",
            fragment: "terrain_fragment",
            layouts: &[&scene_layout],
            format: HDR,
            blend: None,
            depth: Some((true, wgpu::CompareFunction::Greater)),
        });
        let sky_pipeline = pipeline(gpu, PipelineSpec {
            source: &sky_src,
            vertex: "sky_vertex",
            fragment: "sky_fragment",
            layouts: &[&scene_layout],
            format: HDR,
            blend: None,
            depth: Some((false, wgpu::CompareFunction::GreaterEqual)),
        });
        let premultiplied = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let clouds_pipeline = pipeline(gpu, PipelineSpec {
            source: &clouds_src,
            vertex: "clouds_vertex",
            fragment: "clouds_fragment",
            layouts: &[&scene_layout, &clouds_layout],
            format: HDR,
            blend: Some(premultiplied),
            depth: None,
        });
        let tonemap_pipeline = pipeline(gpu, PipelineSpec {
            source: &tonemap_src,
            vertex: "tonemap_vertex",
            fragment: "tonemap_fragment",
            layouts: &[&tonemap_layout],
            format,
            blend: None,
            depth: None,
        });
        Renderer {
            format,
            frame,
            scene,
            near,
            far,
            sky_table,
            sky_light,
            sky_table_group,
            sky_light_group,
            light_volume,
            occupancy,
            light_group,
            sunlight_size,
            bricks_size,
            scene_layout,
            scene_group,
            clouds_layout,
            tonemap_layout,
            terrain_pipeline,
            sky_pipeline,
            clouds_pipeline,
            tonemap_pipeline,
            trees,
            targets: None,
            forest: [1.0, crate::forest::CELL as f32, 0.0, 1.0],
            live_forest: false,
            stale_bricks: true,
        }
    }

    /// Binds a live forest for the drawing passes; `north` is the unit vector north in the
    /// box's frame.
    pub fn attach_forest(&mut self, gpu: &Gpu, atmosphere: &Atmosphere, forest: &Forest, north: [f32; 2]) {
        self.scene_group = self.scene.group(gpu, &self.scene_layout, atmosphere, &forest.state);
        self.trees.attach(gpu, &trees::Inputs { frame: &self.scene.frame, heights: &self.scene.heights }, &forest.state);
        self.forest = [forest.n as f32, forest.cell as f32, north[0], north[1]];
        self.live_forest = true;
    }

    fn ensure_targets(&mut self, gpu: &Gpu, size: [u32; 2]) {
        if self.targets.as_ref().map(|t| t.size) != Some(size) {
            use wgpu::TextureUsages as U;
            let hdr = texture(gpu, "hdr", [size[0], size[1], 1], wgpu::TextureDimension::D2, HDR, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING).create_view(&Default::default());
            let depth = texture(gpu, "depth", [size[0], size[1], 1], wgpu::TextureDimension::D2, DEPTH, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING).create_view(&Default::default());
            let clouds_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("clouds"),
                layout: &self.clouds_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth) }],
            });
            let tonemap_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tonemap"),
                layout: &self.tonemap_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: whole(&self.scene.frame) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr) },
                ],
            });
            self.targets = Some(Targets { size, hdr, depth, clouds_group, tonemap_group });
        }
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Records the frame `view` of `atmosphere` into `encoder`, drawn into `target` of `size`.
    pub fn render(&mut self, gpu: &Gpu, atmosphere: &Atmosphere, view: &View, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, size: [u32; 2]) {
        let aspect = size[0] as f32 / size[1] as f32;
        let vp = view.camera.view_proj(aspect);
        let eye = view.camera.eye();
        let g = &atmosphere.grid;
        let d = g.d;
        let lo = [0.0, 0.0, g.z0];
        let hi = [g.n[0] as f32 * d, g.n[1] as f32 * d, g.z0 + g.n[2] as f32 * d];
        let rho0 = atmosphere.layers[0].rho;
        let mid = (g.n[2] / 2) as usize;
        let scale_height = (mid as f32 + 0.5) * d / (rho0 / atmosphere.layers[mid].rho).ln();
        // The wind at 4500 m, where the clouds mostly are, moves their sub-grid billows.
        let k = (((4500.0 - g.z0) / d) as usize).min(g.n[2] as usize - 1);
        let cloud_wind = atmosphere.layers[k].u;
        // The reference temperature at 2000 m and its lapse up to 3000 m, for the forest.
        let t_at = |z: f32| atmosphere.layers[(((z - g.z0) / d).max(0.0) as usize).min(g.n[2] as usize - 1)].t;
        let t2000 = t_at(2000.0);
        let lapse = (t_at(3000.0) - t2000) / 1000.0;
        self.frame = FrameUniform {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            eye: [eye.x, eye.y, eye.z, view.exposure],
            sun: [view.sun.x, view.sun.y, view.sun.z, (g.step % 1024) as f32],
            box_min: [lo[0], lo[1], lo[2], d],
            box_max: [hi[0], hi[1], hi[2], rho0],
            terrain: self.near,
            land: self.far,
            size: [size[0] as f32, size[1] as f32, 1.0 / size[0] as f32, 1.0 / size[1] as f32],
            air: [scale_height, view.snow_line, view.time, if self.live_forest { 1.0 } else { 0.0 }],
            drift: [cloud_wind, 0.0, 0.0, 0.0],
            forest: self.forest,
            climate: [t2000 - 273.15, lapse, view.rain, 0.0],
        };
        gpu.queue.write_buffer(&self.scene.frame, 0, bytemuck::bytes_of(&self.frame));
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.sky_table.run(&mut pass, &self.sky_table_group, [256, 128, 1]);
            self.sky_light.run(&mut pass, &self.sky_light_group, [1, 1, 1]);
            if self.stale_bricks {
                let group = self.occupancy.bind(gpu, &[whole(&self.scene.frame), wgpu::BindingResource::TextureView(&atmosphere.density_view), wgpu::BindingResource::TextureView(&self.scene.bricks)]);
                self.occupancy.run(&mut pass, &group, self.bricks_size);
                self.stale_bricks = false;
            }
            self.light_volume.run(&mut pass, &self.light_group, self.sunlight_size);
            self.trees.cull(gpu, &mut pass);
        }
        let quads = |map: [f32; 4]| 6 * (map[3] as u32 - 1) * (map[3] as u32 - 1);
        self.ensure_targets(gpu, size);
        let t = self.targets.as_ref().unwrap();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.scene_group, &[]);
            pass.set_pipeline(&self.terrain_pipeline);
            pass.draw(0..quads(self.near), 0..1);
            pass.draw(0..quads(self.far), 1..2);
            self.trees.draw(&mut pass);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clouds"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_bind_group(0, &self.scene_group, &[]);
            pass.set_bind_group(1, &t.clouds_group, &[]);
            pass.set_pipeline(&self.clouds_pipeline);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tonemap"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_bind_group(0, &t.tonemap_group, &[]);
            pass.set_pipeline(&self.tonemap_pipeline);
            pass.draw(0..3, 0..1);
        }
    }
}
