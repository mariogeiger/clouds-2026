//! gpu: the device, and compute kernels whose bindings are declared once, in order.
//!
//! Every compute kernel of clouds has a single bind group, group 0, whose bindings are numbered
//! from 0 in the order its [`Slot`]s are listed; a [`Slot::Skip`] leaves its number out of the
//! kernel, for bindings its source declares but its entry point does not use. A kernel is
//! built from WGSL sources concatenated in order (WGSL has no includes) and dispatched over a
//! grid of invocations, rounded up to its workgroup size.

use wgpu::util::DeviceExt;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::Adapter,
}

/// The limits clouds asks for: the adapter's own, so that a 300³ field (108 MB) fits a binding
/// even where the default (128 MiB) would be tight for the faces' 301×300×300.
pub fn limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let a = adapter.limits();
    wgpu::Limits {
        max_buffer_size: a.max_buffer_size,
        max_storage_buffer_binding_size: a.max_storage_buffer_binding_size,
        max_storage_buffers_per_shader_stage: a.max_storage_buffers_per_shader_stage.min(16),
        max_storage_textures_per_shader_stage: a.max_storage_textures_per_shader_stage.min(8),
        max_compute_workgroup_storage_size: a.max_compute_workgroup_storage_size,
        max_texture_dimension_3d: a.max_texture_dimension_3d,
        max_texture_dimension_2d: a.max_texture_dimension_2d,
        max_uniform_buffer_binding_size: a.max_uniform_buffer_binding_size.min(65536),
        ..wgpu::Limits::default().using_resolution(a.clone())
    }
}

impl Gpu {
    pub async fn new(instance: &wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Gpu, String> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| format!("no WebGPU adapter: {e}"))?;
        let mut features = wgpu::Features::empty();
        for f in [wgpu::Features::FLOAT32_FILTERABLE, wgpu::Features::TIMESTAMP_QUERY] {
            if adapter.features().contains(f) {
                features |= f;
            }
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("clouds"),
                required_features: features,
                required_limits: limits(&adapter),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no WebGPU device: {e}"))?;
        Ok(Gpu { device, queue, adapter })
    }

    pub fn buffer(&self, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16).next_multiple_of(4),
            usage,
            mapped_at_creation: false,
        })
    }

    /// A storage buffer of `n` 32-bit words, zeroed.
    pub fn words(&self, label: &str, n: usize) -> wgpu::Buffer {
        self.buffer(label, 4 * n as u64, STORAGE)
    }

    pub fn buffer_init(&self, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let mut bytes = contents.to_vec();
        bytes.resize(bytes.len().max(16).next_multiple_of(4), 0);
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &bytes, usage })
    }

    pub fn uniform<T: bytemuck::Pod>(&self, label: &str, value: &T) -> wgpu::Buffer {
        self.buffer_init(label, bytemuck::bytes_of(value), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)
    }
}

pub const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

/// What a binding of a compute kernel holds.
#[derive(Clone, Copy)]
pub enum Slot {
    Uniform,
    Read,
    ReadWrite,
    /// A 3D storage texture the kernel writes.
    Write3d(wgpu::TextureFormat),
    /// A 2D storage texture the kernel writes.
    Write2d(wgpu::TextureFormat),
    /// A float 3D texture it samples (filterable), a 2D one it samples or loads.
    Sampled3d,
    Texture2d { filterable: bool },
    /// A filtering sampler.
    Sampler,
    /// No binding at this number.
    Skip,
}

impl Slot {
    fn entry(self, binding: u32) -> wgpu::BindGroupLayoutEntry {
        let storage = |read_only| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let ty = match self {
            Slot::Uniform => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            Slot::Read => storage(true),
            Slot::ReadWrite => storage(false),
            Slot::Write3d(format) => wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D3,
            },
            Slot::Write2d(format) => wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            Slot::Sampled3d => wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            Slot::Texture2d { filterable } => wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            Slot::Sampler => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            Slot::Skip => unreachable!(),
        };
        wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None }
    }
}

pub struct Kernel {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
    pub workgroup: [u32; 3],
    /// The binding numbers of the kernel's slots, those not skipped.
    bindings: Vec<u32>,
}

impl Kernel {
    /// The kernel `entry` of `source`, whose `@workgroup_size` must be `workgroup`.
    pub fn new(gpu: &Gpu, source: &str, entry: &str, slots: &[Slot], workgroup: [u32; 3]) -> Kernel {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(entry),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let bindings: Vec<u32> =
            slots.iter().enumerate().filter(|(_, s)| !matches!(s, Slot::Skip)).map(|(i, _)| i as u32).collect();
        let entries: Vec<_> = bindings.iter().map(|&i| slots[i as usize].entry(i)).collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(entry), entries: &entries });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        Kernel { pipeline, layout, workgroup, bindings }
    }

    /// A bind group of `resources`, one per slot not skipped, in order.
    pub fn bind(&self, gpu: &Gpu, resources: &[wgpu::BindingResource]) -> wgpu::BindGroup {
        assert_eq!(resources.len(), self.bindings.len(), "one resource per slot not skipped");
        let entries: Vec<_> = resources
            .iter()
            .zip(&self.bindings)
            .map(|(r, &binding)| wgpu::BindGroupEntry { binding, resource: r.clone() })
            .collect();
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.layout, entries: &entries })
    }

    /// Runs the kernel once per point of `size`.
    pub fn run(&self, pass: &mut wgpu::ComputePass, group: &wgpu::BindGroup, size: [u32; 3]) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        let [x, y, z] = std::array::from_fn(|a| size[a].div_ceil(self.workgroup[a]).max(1));
        pass.dispatch_workgroups(x, y, z);
    }
}

/// Shorthand for binding a whole buffer.
pub fn whole(buffer: &wgpu::Buffer) -> wgpu::BindingResource<'_> {
    buffer.as_entire_binding()
}
