// light.wgsl: how much sunlight reaches each point of the box, and where the clouds are.
//
// light_volume, on a grid of half the cells: the optical depth of cloud and precipitation from
// the point toward the sun and straight up (for the sky's light), and whether the terrain
// hides the sun from it, marched in steps growing by 6 %. occupancy: whether any cell of each
// brick of 8³ cells or its rim holds precipitation or air the sub-grid fluctuations could
// saturate, so the cloud march can leap over the others.

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var density: texture_3d<f32>;
@group(0) @binding(2) var linear: sampler;
@group(0) @binding(3) var heights: texture_2d<f32>;
@group(0) @binding(4) var out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var bricks: texture_storage_3d<rgba8unorm, write>;

@compute @workgroup_size(4, 4, 4)
fn light_volume(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(out);
    if (any(id >= dims)) { return; }
    let size = frame.box_max.xyz - frame.box_min.xyz;
    let p0 = frame.box_min.xyz + (vec3<f32>(id) + 0.5) / vec3<f32>(dims) * size;
    let cell = size.x / f32(dims.x);
    let sun = frame.sun.xyz;
    var tau = 0.0;
    var lit = select(0.0, 1.0, sun.z > -0.01);
    var t = 0.25 * cell;
    var dt = 0.5 * cell;
    for (var i = 0; i < 72 && lit > 0.0; i++) {
        let p = p0 + sun * t;
        if (p.z > max(frame.box_max.z, 4900.0)) { break; }
        if (p.z < terrain_height(p.xy)) {
            lit = 0.0;
            break;
        }
        tau += water_at(p, 0.0).sigma * dt;
        if (tau > 60.0) { break; }
        t += dt;
        dt *= 1.06;
    }
    var up = 0.0;
    t = 0.25 * cell;
    dt = 0.5 * cell;
    for (var i = 0; i < 32; i++) {
        let p = p0 + vec3<f32>(0.0, 0.0, t);
        if (p.z > frame.box_max.z) { break; }
        up += water_at(p, 0.0).sigma * dt;
        t += dt;
        dt *= 1.12;
    }
    textureStore(out, id, vec4<f32>(tau, up, lit, 1.0));
}

@compute @workgroup_size(4, 4, 4)
fn occupancy(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(bricks);
    if (any(id >= dims)) { return; }
    let n = vec3<i32>(textureDimensions(density));
    let lo = max(vec3<i32>(id) * 8 - 1, vec3<i32>(0));
    let hi = min(vec3<i32>(id) * 8 + 9, n);
    var m = 0.0;
    for (var z = lo.z; z < hi.z; z++) {
        let altitude = frame.box_min.z + (f32(z) + 0.5) * frame.box_min.w;
        for (var y = lo.y; y < hi.y; y++) {
            for (var x = lo.x; x < hi.x; x++) {
                let s = textureLoad(density, vec3<i32>(x, y, z), 0);
                let reach = subgrid_reach(decode_temperature(s.b), altitude);
                m = max(m, max(decode_excess(s.r) + reach, s.g));
            }
        }
    }
    textureStore(bricks, id, vec4<f32>(select(0.0, 1.0, m > 0.0), 0.0, 0.0, 1.0));
}
