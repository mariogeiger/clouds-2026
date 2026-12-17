// sky_compute.wgsl: the kernels that fill the sky-view table and the scene's light (sky.wgsl).

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var table: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<storage, read_write> light_out: Light;

@compute @workgroup_size(16, 16, 1)
fn sky_table(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= TABLE)) { return; }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(TABLE);
    let dir = sky_direction(uv, frame.sun.xyz);
    textureStore(table, id.xy, vec4<f32>(single_scattering(dir, clamp(frame.eye.z, 0.0, 30000.0)), 1.0));
}

// The scene lies about this altitude: the light on its land and clouds is the light there,
// whatever the altitude of the eye that looks at it.
const SCENE_ALTITUDE: f32 = 3000.0;
const ELEVATIONS: u32 = 16u;
const AZIMUTHS: u32 = 16u;
const LIGHT_THREADS: u32 = 256u;

var<workgroup> sky_sum: array<vec3<f32>, LIGHT_THREADS>;
var<workgroup> horizon_sum: array<vec3<f32>, LIGHT_THREADS>;

// The sun's irradiance and the sky's on a horizontal surface at the scene's altitude, and the
// horizon's radiance there: the sky's single scattering summed over the upper hemisphere,
// cosine weighted, one direction a thread. The sky is symmetric about the sun's vertical
// plane, so half the azimuths, measured from the sun's, count twice.
@compute @workgroup_size(256, 1, 1)
fn sky_light(@builtin(local_invocation_index) i: u32) {
    let sun = frame.sun.xyz;
    let toward = normalize(vec2<f32>(sun.x, sun.y) + vec2<f32>(1e-6, 0.0));
    let de = 0.5 * PI / f32(ELEVATIONS);
    let da = PI / f32(AZIMUTHS);
    let el = (f32(i % ELEVATIONS) + 0.5) * de;
    let az = (f32(i / ELEVATIONS) + 0.5) * da;
    let across = vec2<f32>(cos(az) * toward.x - sin(az) * toward.y, sin(az) * toward.x + cos(az) * toward.y);
    let dir = vec3<f32>(cos(el) * across, sin(el));
    let sky = single_scattering(dir, SCENE_ALTITUDE) * sin(el) * cos(el) * de * 2.0 * da;
    var horizon = vec3<f32>(0.0);
    if (i < AZIMUTHS) {
        let a = (f32(i) + 0.5) * da;
        let level = vec2<f32>(cos(a) * toward.x - sin(a) * toward.y, sin(a) * toward.x + cos(a) * toward.y);
        horizon = single_scattering(vec3<f32>(0.9998 * level, 0.02), SCENE_ALTITUDE) / f32(AZIMUTHS);
    }
    sky_sum[i] = sky;
    horizon_sum[i] = horizon;
    workgroupBarrier();
    for (var stride = LIGHT_THREADS / 2u; stride > 0u; stride /= 2u) {
        if (i < stride) {
            sky_sum[i] += sky_sum[i + stride];
            horizon_sum[i] += horizon_sum[i + stride];
        }
        workgroupBarrier();
    }
    if (i == 0u) {
        let up = smoothstep(-0.02, 0.02, sun.z);
        light_out.sun = vec4<f32>(SUN_IRRADIANCE * transmittance_to_space(SCENE_ALTITUDE, sun.z) * up, 0.0);
        light_out.sky = vec4<f32>(sky_sum[0], 0.0);
        light_out.horizon = vec4<f32>(horizon_sum[0], 0.0);
    }
}
