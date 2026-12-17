// sky_compute.wgsl: the kernels that fill the sky-view table and the scene's light (sky.wgsl).

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var table: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var table_read: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> light_out: Light;

@compute @workgroup_size(16, 16, 1)
fn sky_table(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= TABLE)) { return; }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(TABLE);
    let dir = sky_direction(uv, frame.sun.xyz);
    textureStore(table, id.xy, vec4<f32>(single_scattering(dir, clamp(frame.eye.z, 0.0, 30000.0)), 1.0));
}

fn table_at(dir: vec3<f32>) -> vec3<f32> {
    let uv = sky_uv(dir, frame.sun.xyz);
    let texel = min(vec2<u32>(uv * vec2<f32>(TABLE)), TABLE - vec2<u32>(1u));
    return textureLoad(table_read, texel, 0).rgb;
}

// The sun's irradiance and the sky's on a horizontal surface at 3000 m, and the horizon's
// radiance.
@compute @workgroup_size(1)
fn sky_light() {
    let sun = frame.sun.xyz;
    var sky = vec3<f32>(0.0);
    var horizon = vec3<f32>(0.0);
    let ne = 16;
    let na = 32;
    let de = 0.5 * PI / f32(ne);
    let da = 2.0 * PI / f32(na);
    for (var a = 0; a < na; a++) {
        let az = (f32(a) + 0.5) * da;
        for (var e = 0; e < ne; e++) {
            let el = (f32(e) + 0.5) * de;
            let dir = vec3<f32>(cos(el) * cos(az), cos(el) * sin(az), sin(el));
            sky += table_at(dir) * sin(el) * cos(el) * de * da;
        }
        horizon += table_at(vec3<f32>(cos(az), sin(az), 0.02)) / f32(na);
    }
    let up = smoothstep(-0.02, 0.02, sun.z);
    light_out.sun = vec4<f32>(SUN_IRRADIANCE * transmittance_to_space(3000.0, sun.z) * up, 0.0);
    light_out.sky = vec4<f32>(sky, 0.0);
    light_out.horizon = vec4<f32>(horizon, 0.0);
}
