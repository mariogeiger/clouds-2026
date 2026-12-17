// clouds.wgsl: the box's clouds and precipitation, ray marched in front of the opaque scene.
//
// Along each eye ray the march leaps over empty bricks (light.wgsl) and, in the others, steps
// 0.6 cells at a time, integrating extinction and in-scattering exactly over each step for
// its constant extinction (Hillaire 2015). In-scattered light: the sun's through the optical
// depth the light volume holds, with the multiple-scattering octaves of Wrenninge (2013),
// weighted so that a thick cloud reflects about 0.8 of the sun as real ones do, and a
// two-lobed Henyey–Greenstein phase; the sky's, dimmed by the water above. The result is
// premultiplied: the pass adds its light to the scene times its transmittance.

@group(1) @binding(0) var scene_depth: texture_depth_2d;

struct CloudOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn clouds_vertex(@builtin(vertex_index) i: u32) -> CloudOut {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return CloudOut(vec4<f32>(xy, 0.0, 1.0), xy);
}

// Tile of the billows (m), and the fluctuation of humidity they make at p, −1 to 1, seen from
// `distance` metres: the variability on the scales the grid's transport smooths away, drifting
// with the wind. The finer octaves fade with distance, where a pixel would alias them.
const BILLOWS: f32 = 3000.0;
fn subgrid(p: vec3<f32>, distance: f32) -> f32 {
    let q = (p - frame.drift.xyz * frame.air.z) / BILLOWS;
    let b = textureSampleLevel(billows, tiled, q, 0.0);
    let fine = 0.5 * clamp(1.5 - distance / 12000.0, 0.0, 1.0);
    return 2.0 * (b.r - 0.5 + fine * (b.g - 0.5));
}

fn phase(c: f32, scale: f32) -> f32 {
    return mix(henyey_greenstein(c, -0.25 * scale), henyey_greenstein(c, 0.8 * scale), 0.75);
}

// Radiance scattered toward the eye per unit of extinction at p. The optical depth toward the
// sun is marched at full resolution over the first four cells, where the light volume's
// coarser cells would blur a cloud's sunlit skin, and read from the light volume beyond.
fn in_scattered(p: vec3<f32>, c: f32, distance: f32) -> vec3<f32> {
    let d = frame.box_min.w;
    let toward = frame.sun.xyz;
    var near = 0.0;
    let offsets = array<f32, 4>(0.25, 0.75, 1.75, 3.25);
    let widths = array<f32, 4>(0.5, 0.5, 1.5, 1.5);
    for (var i = 0; i < 4; i++) {
        let q = p + toward * offsets[i] * d;
        near += water_at(q, subgrid(q, distance)).sigma * widths[i] * d;
    }
    let far = textureSampleLevel(sunlight, linear, box_uvw(p + toward * 4.0 * d), 0.0);
    let lv = vec4<f32>(near + far.r, textureSampleLevel(sunlight, linear, box_uvw(p), 0.0).g, far.b, 1.0);
    var sun = 0.0;
    var a = 1.0;
    var b = 1.0;
    var s = 1.0;
    for (var i = 0; i < 6; i++) {
        sun += a * exp(-b * lv.r) * phase(c, s);
        a *= 0.7;
        b *= 0.3;
        s *= 0.45;
    }
    // Isotropic light from all around: half the sum of the irradiances on both faces of a
    // vertical surface, over π.
    return light.sun.rgb * sun * lv.b + diffuse(lv.g, 0.0) / PI;
}

const BRICK: f32 = 8.0;

@fragment
fn clouds_fragment(in: CloudOut) -> @location(0) vec4<f32> {
    let px = vec2<u32>(in.clip.xy);
    let far = frame.inv_view_proj * vec4<f32>(in.ndc, 0.0001, 1.0);
    let eye = frame.eye.xyz;
    let dir = normalize(far.xyz / far.w - eye);
    var t_scene = 1e9;
    let depth = textureLoad(scene_depth, px, 0);
    if (depth > 0.0) {
        let w = frame.inv_view_proj * vec4<f32>(in.ndc, depth, 1.0);
        t_scene = length(w.xyz / w.w - eye);
    }
    let lo = frame.box_min.xyz;
    let hi = frame.box_max.xyz;
    let inv = 1.0 / dir;
    let ta = (lo - eye) * inv;
    let tb = (hi - eye) * inv;
    let t_in = max(max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z)), 0.0);
    let t_out = min(min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z)), t_scene);
    if (t_out <= t_in) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }

    let d = frame.box_min.w;
    let step = 0.6 * d;
    let brick = BRICK * d;
    let bricks = vec3<i32>(textureDimensions(occupancy));
    let jitter = hash(px + vec2<u32>(u32(frame.sun.w) % 7u * 1931u, 0u));
    let c = dot(dir, frame.sun.xyz);
    var t = t_in + jitter * step;
    var through = 1.0;
    var radiance = vec3<f32>(0.0);
    var t_first = -1.0;
    for (var n = 0; n < 640; n++) {
        if (t >= t_out || through < 0.004) { break; }
        let p = eye + dir * t;
        let b = clamp(vec3<i32>(floor((p - lo) / brick)), vec3<i32>(0), bricks - vec3<i32>(1));
        if (textureLoad(occupancy, b, 0).r == 0.0) {
            // Leap to where the ray leaves this brick.
            let bl = lo + vec3<f32>(b) * brick;
            let exit = select(bl - eye, bl + brick - eye, dir > vec3<f32>(0.0)) * inv;
            t = max(min(min(exit.x, exit.y), exit.z), t) + (0.05 + jitter) * step;
            continue;
        }
        let w = water_at(p, subgrid(p, t));
        if (w.sigma > 1e-7) {
            if (t_first < 0.0) { t_first = t; }
            let k = exp(-w.sigma * step);
            radiance += through * in_scattered(p, c, t) * (1.0 - k);
            through *= k;
        }
        t += step;
    }
    if (t_first < 0.0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let haze = aerial(dir, t_first, light.horizon.rgb);
    return vec4<f32>(radiance * haze[0] + haze[1] * (1.0 - through), through);
}
