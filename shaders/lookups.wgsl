// lookups.wgsl: the terrain's height and the water's extinction at a point, for the drawing
// passes and the light volume alike; each program binds `frame`, `heights`, `density` and
// `linear` itself.

// Height of the terrain (m) at world (x, y), bilinear in the heightmap.
fn terrain_height(p: vec2<f32>) -> f32 {
    let n = u32(frame.terrain.w);
    let q = clamp((p - frame.terrain.xy) / frame.terrain.z, vec2<f32>(0.0), vec2<f32>(f32(n - 1u)));
    let i = min(vec2<u32>(q), vec2<u32>(n - 2u));
    let f = q - vec2<f32>(i);
    let h00 = textureLoad(heights, i, 0).r;
    let h10 = textureLoad(heights, i + vec2<u32>(1u, 0u), 0).r;
    let h01 = textureLoad(heights, i + vec2<u32>(0u, 1u), 0).r;
    let h11 = textureLoad(heights, i + vec2<u32>(1u, 1u), 0).r;
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

// Width of the band along the near heightmap's edge where it morphs into the far one (m).
const MORPH: f32 = 2000.0;

// Whether box point p lies within the near heightmap, `margin` metres inside its edge.
fn in_near(p: vec2<f32>, margin: f32) -> bool {
    let q = p - frame.terrain.xy;
    let side = (frame.terrain.w - 1.0) * frame.terrain.z;
    return all(q >= vec2<f32>(margin)) && all(q <= vec2<f32>(side - margin));
}

fn box_uvw(p: vec3<f32>) -> vec3<f32> {
    return (p - frame.box_min.xyz) / (frame.box_max.xyz - frame.box_min.xyz);
}

// Fades the clouds over the last 600 m before the side walls and the outflow, which would
// otherwise show where the box ends.
fn wall_fade(p: vec3<f32>) -> f32 {
    let lo = frame.box_min.xyz;
    let hi = frame.box_max.xyz;
    let edge = min(min(p.y - lo.y, hi.y - p.y), hi.x - p.x);
    return smoothstep(0.0, 600.0, edge);
}

struct Water { sigma: f32, cloud: f32, temperature: f32 }

// The largest fluctuation of the saturation excess (kg/kg) the renderer adds at temperature t
// (K) and altitude z (m): SUBGRID times the saturation mixing ratio over water (Magnus).
fn subgrid_reach(t: f32, z: f32) -> f32 {
    let pressure = air_density(z) * 287.0 * t;
    return SUBGRID * 0.622 * 611.2 * exp(17.67 * (t - 273.15) / (t - 29.65)) / pressure;
}

// Extinction (1/m) of cloud and precipitation at p, and the cloud's share of it; `subgrid`,
// −1 to 1, times the reach of the sub-grid fluctuations is added to the saturation excess the
// grid resolves, as the fluctuations of humidity no grid resolves.
fn water_at(p: vec3<f32>, subgrid: f32) -> Water {
    let uvw = box_uvw(p);
    if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) { return Water(0.0, 0.0, 273.0); }
    let s = textureSampleLevel(density, linear, uvw, 0.0);
    let rho = air_density(p.z);
    let t = decode_temperature(s.b);
    let liquid = clamp((t - 253.15) / 20.0, 0.0, 1.0);
    let rain = clamp(t - 273.15, 0.0, 1.0);
    var excess = decode_excess(s.r);
    if (subgrid != 0.0) { excess += subgrid_reach(t, p.z) * subgrid; }
    let c = cloud_extinction(rho * max(excess, 0.0), liquid);
    let r = precipitation_extinction(rho * s.g * s.g * QR_MAX, rain);
    let f = wall_fade(p);
    return Water((c + r) * f, c / max(c + r, 1e-12), t);
}
