// scene.wgsl: the resources every drawing pass reads, bound as group 0. Goes with frame.wgsl,
// coding.wgsl and lookups.wgsl.

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> light: Light;
@group(0) @binding(2) var sky_lut: texture_2d<f32>;
@group(0) @binding(3) var linear: sampler;
@group(0) @binding(4) var heights: texture_2d<f32>;
@group(0) @binding(5) var density: texture_3d<f32>;
@group(0) @binding(6) var sunlight: texture_3d<f32>;
@group(0) @binding(7) var occupancy: texture_3d<f32>;
@group(0) @binding(8) var<storage, read> ground: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> forest: array<vec4<f32>>;
@group(0) @binding(10) var land: texture_2d<f32>;
@group(0) @binding(11) var billows: texture_3d<f32>;
@group(0) @binding(12) var tiled: sampler;

fn sky_radiance(dir: vec3<f32>) -> vec3<f32> {
    return textureSampleLevel(sky_lut, linear, sky_uv(dir, frame.sun.xyz), 0.0).rgb;
}

// Diffuse irradiance under water of optical depth `up` straight up, on a surface whose normal
// points `n_up` upward: the sky's light through the water and the sun's scattered on its way,
// from above; and from below and around, the light the mountains reflect, at an albedo of 0.25.
fn diffuse(up: f32, n_up: f32) -> vec3<f32> {
    let through = cloud_transmittance(up);
    let sun = light.sun.rgb * max(frame.sun.z, 0.0);
    let scattered = sun * max(through - exp(-up / max(frame.sun.z, 0.05)), 0.0);
    let reflected = 0.25 * (sun * through + light.sky.rgb);
    return (light.sky.rgb * through + scattered) * (0.55 + 0.45 * n_up) + reflected * (0.5 - 0.35 * n_up);
}
