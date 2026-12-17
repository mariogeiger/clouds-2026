// terrain.wgsl: the ground, from the heightmap: rock, meadow, perennial and fresh snow, wet
// after rain; lit by the sun through the clouds, shadowed by the mountains, and by the sky.

struct TerrainOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) far: u32,
}

// Height (m) of the far heightmap at box point p, bilinear.
fn far_height(p: vec2<f32>) -> f32 {
    let n = u32(frame.land.w);
    let q = clamp((p - frame.land.xy) / frame.land.z, vec2<f32>(0.0), vec2<f32>(f32(n - 1u)));
    let i = min(vec2<u32>(q), vec2<u32>(n - 2u));
    let f = q - vec2<f32>(i);
    let h00 = textureLoad(land, i, 0).r;
    let h10 = textureLoad(land, i + vec2<u32>(1u, 0u), 0).r;
    let h01 = textureLoad(land, i + vec2<u32>(0u, 1u), 0).r;
    let h11 = textureLoad(land, i + vec2<u32>(1u, 1u), 0).r;
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

// How far the near heightmap has morphed into the far one at p: 0 inside, rising to 1 over
// the band MORPH wide along its edge, so that the two meet without a seam.
fn near_fade(p: vec2<f32>) -> f32 {
    let q = p - frame.terrain.xy;
    let side = (frame.terrain.w - 1.0) * frame.terrain.z;
    let edge = min(min(q.x, side - q.x), min(q.y, side - q.y));
    return 1.0 - smoothstep(0.0, MORPH, edge);
}

// Sample g of the near heightmap (map 0), morphed toward its edge, or of the far one (map 1).
fn grid_height(map: u32, g: vec2<i32>) -> f32 {
    let n = i32(select(frame.terrain.w, frame.land.w, map == 1u));
    let c = clamp(g, vec2<i32>(0), vec2<i32>(n - 1));
    if (map == 1u) { return textureLoad(land, c, 0).r; }
    let p = frame.terrain.xy + vec2<f32>(c) * frame.terrain.z;
    return mix(textureLoad(heights, c, 0).r, far_height(p), near_fade(p));
}

// One quad of a heightmap per six vertices, no buffers: instance 0 draws the near map,
// instance 1 the far one.
@vertex
fn terrain_vertex(@builtin(vertex_index) vi: u32, @builtin(instance_index) map: u32) -> TerrainOut {
    let place = select(frame.terrain, frame.land, map == 1u);
    let n = u32(place.w);
    let quad = vi / 6u;
    let corner = vi % 6u;
    let offsets = array<vec2<u32>, 6>(vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u),
                                      vec2<u32>(1u, 0u), vec2<u32>(1u, 1u), vec2<u32>(0u, 1u));
    let g = vec2<i32>(vec2<u32>(quad % (n - 1u), quad / (n - 1u)) + offsets[corner]);
    let s = place.z;
    let world = vec3<f32>(place.xy + vec2<f32>(g) * s, grid_height(map, g));
    let dx = (grid_height(map, g + vec2<i32>(1, 0)) - grid_height(map, g - vec2<i32>(1, 0))) / (2.0 * s);
    let dy = (grid_height(map, g + vec2<i32>(0, 1)) - grid_height(map, g - vec2<i32>(0, 1))) / (2.0 * s);
    var out: TerrainOut;
    out.clip = frame.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.normal = vec3<f32>(-dx, -dy, 1.0);
    out.far = map;
    return out;
}

// Height of the ground drawn at (x, y): the near heightmap's within it, morphing into the
// far one's toward its edge, and the far one's beyond.
fn ground_height(p: vec2<f32>) -> f32 {
    if (in_near(p, MORPH)) { return terrain_height(p); }
    if (in_near(p, 0.0)) { return mix(terrain_height(p), far_height(p), near_fade(p)); }
    return far_height(p);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash(vec2<u32>(i + vec2<i32>(100000)));
    let b = hash(vec2<u32>(i + vec2<i32>(100001, 100000)));
    let c = hash(vec2<u32>(i + vec2<i32>(100000, 100001)));
    let d = hash(vec2<u32>(i + vec2<i32>(100001)));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    return 0.5 * value_noise(p) + 0.25 * value_noise(2.03 * p) + 0.125 * value_noise(4.07 * p) + 0.0625 * value_noise(8.1 * p);
}

// Soft shadow of the terrain toward the sun, marched along the heightmap.
fn sun_visibility(p: vec3<f32>, sun: vec3<f32>) -> f32 {
    if (sun.z <= -0.01) { return 0.0; }
    var res = 1.0;
    var t = 8.0;
    for (var i = 0; i < 56; i++) {
        let q = p + sun * t;
        if (q.z > 4900.0) { break; }
        let h = q.z - ground_height(q.xy);
        if (h < 0.0) { return 0.0; }
        res = min(res, 6.0 * h / t);
        t = t * 1.12 + 6.0;
    }
    return clamp(res, 0.0, 1.0);
}

// The simulation's record of the ground under world point p: rain and snow fallen (mm),
// precipitation now (mm/h), air temperature (K); zero outside the box.
fn ground_at(p: vec2<f32>) -> vec4<f32> {
    let d = frame.box_min.w;
    let n = vec2<u32>(round((frame.box_max.xy - frame.box_min.xy) / d));
    let q = (p - frame.box_min.xy) / d;
    if (any(q < vec2<f32>(0.0)) || any(q >= vec2<f32>(n))) { return vec4<f32>(0.0); }
    let c = vec2<u32>(q);
    return ground[c.y * n.x + c.x];
}

@fragment
fn terrain_fragment(in: TerrainOut) -> @location(0) vec4<f32> {
    let p = in.world;
    // The far map gives way to the near one a cell of its own inside the near one's edge.
    if (in.far == 1u && in_near(p.xy, frame.land.z)) { discard; }
    let n = normalize(in.normal);
    let steep = 1.0 - n.z;
    let grain = fbm(p.xy / 60.0);
    let fine = fbm(p.xy / 9.0);

    let rock = mix(vec3<f32>(0.11, 0.10, 0.095), vec3<f32>(0.24, 0.22, 0.20), grain * 0.7 + fine * 0.5);
    let meadow_color = mix(vec3<f32>(0.07, 0.11, 0.035), vec3<f32>(0.13, 0.15, 0.06), fine);
    let meadow = smoothstep(2850.0, 2450.0, p.z + 300.0 * (grain - 0.5)) * (1.0 - smoothstep(0.12, 0.3, steep + 0.1 * (fine - 0.5)));
    var albedo = mix(rock, meadow_color, meadow);
    let crowns = canopy(p.xy, p.z, n);
    albedo = mix(albedo, crowns.rgb, crowns.a);

    let g = ground_at(p.xy);
    // Snow holds on slopes up to about 40°, and slides off those past 50°.
    let sticks = 1.0 - smoothstep(0.22, 0.36, steep + 0.12 * (fine - 0.5));
    let perennial = smoothstep(frame.air.y - 200.0, frame.air.y + 200.0, p.z + 500.0 * (grain - 0.5));
    // Fresh snow, faded over the last kilometre before the box's walls, beyond which no one
    // knows what fell.
    let edge = min(min(p.x - frame.box_min.x, frame.box_max.x - p.x), min(p.y - frame.box_min.y, frame.box_max.y - p.y));
    let fresh = clamp(g.y / 3.0, 0.0, 1.0) * smoothstep(0.0, 1000.0, edge);
    let snow = clamp(max(perennial, fresh) * sticks, 0.0, 1.0) * (1.0 - 0.6 * crowns.a);
    albedo = mix(albedo, vec3<f32>(0.82, 0.85, 0.9), snow);
    let wet = clamp(g.z / 2.0, 0.0, 1.0) * (1.0 - snow) * smoothstep(0.0, 1000.0, edge);
    albedo *= 1.0 - 0.4 * wet;

    let sun = frame.sun.xyz;
    let cosi = max(dot(n, sun), 0.0);
    // The water above: its optical depth toward the sun and straight up.
    var tau = vec2<f32>(0.0);
    let uvw = box_uvw(p + vec3<f32>(0.0, 0.0, frame.box_min.w));
    if (all(uvw >= vec3<f32>(0.0)) && all(uvw <= vec3<f32>(1.0))) {
        tau = textureSampleLevel(sunlight, linear, uvw, 0.0).rg;
    }
    // Marched from the bilinear surface the march tests against, not the mesh's triangles,
    // which dip below it in hollows and would shadow themselves.
    let start = vec3<f32>(p.xy, max(p.z, ground_height(p.xy))) + n * 3.0;
    let shadow = select(0.0, sun_visibility(start, sun), cosi > 0.0);
    let irradiance = light.sun.rgb * cosi * shadow * exp(-tau.x) + diffuse(tau.y, n.z);
    let radiance = albedo / PI * irradiance;

    let to_eye = frame.eye.xyz - p;
    let dist = length(to_eye);
    let haze = aerial(-to_eye / dist, dist, light.horizon.rgb);
    return vec4<f32>(radiance * haze[0] + haze[1], 1.0);
}
