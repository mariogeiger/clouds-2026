//! trees: the forest near the eye drawn tree by tree. Each frame a kernel lists the trees in
//! view within a few kilometres (trees_cull.wgsl), the live stands of the box and, beyond it,
//! those of the climate, and one indirect draw draws them all (trees.wgsl); farther away the
//! terrain's canopy shows the forest.

use super::{HDR, PipelineSpec, pipeline};
use crate::gpu::{Gpu, Kernel, Slot, whole};
use crate::shaders;

/// The most trees one frame draws.
const MAX_TREES: u64 = 1 << 19;
/// Cells a side of the square the cull kernel looks through (CULL of trees_cull.wgsl).
const CULL: u32 = 667;
/// Vertices of a tree (TREE_VERTICES of trees.wgsl).
const VERTICES: u32 = 48;

pub struct Trees {
    cull: Kernel,
    cull_group: wgpu::BindGroup,
    list: wgpu::Buffer,
    draw: wgpu::Buffer,
    group: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
}

/// What the cull kernel reads besides the forest: the frame uniform and the near heightmap.
pub struct Inputs<'a> {
    pub frame: &'a wgpu::Buffer,
    pub heights: &'a wgpu::TextureView,
}

impl Trees {
    pub fn new(gpu: &Gpu, scene_layout: &wgpu::BindGroupLayout, inputs: &Inputs, forest: &wgpu::Buffer) -> Trees {
        use Slot::*;
        let cull = Kernel::new(gpu, &shaders::trees_cull(), "cull_trees", &[Uniform, Skip, Skip, Texture2d { filterable: false }, Read, ReadWrite, ReadWrite], [8, 8, 1]);
        let list = gpu.buffer("trees", 32 * MAX_TREES, wgpu::BufferUsages::STORAGE);
        let draw = gpu.buffer("tree draw", 16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let cull_group = Self::cull_group(gpu, &cull, inputs, forest, &list, &draw);
        let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("trees"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("trees"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: whole(&list) }],
        });
        let source = shaders::trees();
        let pipeline = pipeline(gpu, PipelineSpec {
            source: &source,
            vertex: "tree_vertex",
            fragment: "tree_fragment",
            layouts: &[scene_layout, &layout],
            format: HDR,
            blend: None,
            depth: Some((true, wgpu::CompareFunction::Greater)),
        });
        Trees { cull, cull_group, list, draw, group, pipeline }
    }

    fn cull_group(gpu: &Gpu, cull: &Kernel, inputs: &Inputs, forest: &wgpu::Buffer, list: &wgpu::Buffer, draw: &wgpu::Buffer) -> wgpu::BindGroup {
        cull.bind(gpu, &[whole(inputs.frame), wgpu::BindingResource::TextureView(inputs.heights), whole(forest), whole(list), whole(draw)])
    }

    /// Lists the trees of `forest` from now on.
    pub fn attach(&mut self, gpu: &Gpu, inputs: &Inputs, forest: &wgpu::Buffer) {
        self.cull_group = Self::cull_group(gpu, &self.cull, inputs, forest, &self.list, &self.draw);
    }

    /// Records the listing of this frame's trees; the frame uniform must be written.
    pub fn cull(&self, gpu: &Gpu, pass: &mut wgpu::ComputePass) {
        gpu.queue.write_buffer(&self.draw, 0, bytemuck::cast_slice(&[VERTICES, 0, 0, 0]));
        self.cull.run(pass, &self.cull_group, [CULL, CULL, 1]);
    }

    /// How many trees the last frame drew, read back (for diagnostics: it waits for the GPU).
    pub fn drawn(&self, gpu: &Gpu) -> u32 {
        let staging = gpu.buffer("tree count", 16, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.draw, 0, &staging, 0, 16);
        gpu.queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let words: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
        words[1]
    }

    /// Draws the trees listed, into a pass whose group 0 is the scene's.
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(1, &self.group, &[]);
        pass.draw_indirect(&self.draw, 0);
    }
}
