// frame.wgsl: what every drawing shader shares: the frame, the sky's light, the optics of the
// air and of the water in it.
//
// World coordinates are the simulation box's: x downwind, y across, z altitude, in metres.
// Light is in units where the sun's irradiance outside the atmosphere is π, so that a white
// Lambertian surface facing it has radiance 1.

struct Frame {
    view_proj: mat4x4<f32>,       // world to clip, reversed depth (near 1, far 0)
    inv_view_proj: mat4x4<f32>,
    eye: vec4<f32>,               // camera (m); w: exposure
    sun: vec4<f32>,               // unit vector toward the sun; w: frame index
    box_min: vec4<f32>,           // the simulation box; w: cell edge (m)
    box_max: vec4<f32>,           // w: reference density at the box floor (kg/m³)
    terrain: vec4<f32>,           // near heightmap: origin (x, y), spacing (m), samples a side
    land: vec4<f32>,              // far heightmap, the same
    size: vec4<f32>,              // target width, height, 1/width, 1/height
    air: vec4<f32>,               // x: density scale height (m); y: snow line (m); z: time (s); w: 1 with a live forest
    drift: vec4<f32>,             // the upstream wind where the clouds are (m/s)
    forest: vec4<f32>,            // ecology cells a side, their edge (m), north (x, y)
    climate: vec4<f32>,           // summer air at 2000 m (°C), its lapse (K/m), precipitation (mm/yr)
}

struct Light {
    sun: vec4<f32>,       // sun irradiance reaching the box, after the atmosphere (rgb)
    sky: vec4<f32>,       // irradiance of the sky on a horizontal surface (rgb)
    horizon: vec4<f32>,   // radiance of the sky at the horizon, for haze (rgb)
}

const PI: f32 = 3.14159265;
const SUN_IRRADIANCE: f32 = 3.14159265;

// The atmosphere of Hillaire (2020): Rayleigh, Mie and ozone, the Earth 6360 km in radius;
// its haze thickened to the summer Alps', an aerosol optical depth of 0.1 over 1.8 km.
const EARTH: f32 = 6360e3;
const TOP: f32 = 6460e3;
const RAYLEIGH: vec3<f32> = vec3<f32>(5.802e-6, 13.558e-6, 33.1e-6);
const MIE_SCATTER: f32 = 5.0e-5;
const MIE_EXTINCTION: f32 = 5.55e-5;
const OZONE: vec3<f32> = vec3<f32>(0.650e-6, 1.881e-6, 0.085e-6);

struct Media { scatter_r: vec3<f32>, scatter_m: f32, extinction: vec3<f32> }

fn media(altitude: f32) -> Media {
    let h = max(altitude, 0.0);
    let r = exp(-h / 8000.0);
    let m = exp(-h / 1800.0);
    let o = max(0.0, 1.0 - abs(h - 25000.0) / 15000.0);
    return Media(RAYLEIGH * r, MIE_SCATTER * m, RAYLEIGH * r + MIE_EXTINCTION * m + OZONE * o);
}

fn rayleigh_phase(c: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + c * c); }

// Cornette–Shanks, the Mie phase of haze and, with g ≈ 0.85, of cloud droplets.
fn mie_phase(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + c * c) / ((2.0 + g2) * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}

fn henyey_greenstein(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}

// Distance along a ray from radius r with cosine mu to the sphere of radius R (or −1).
fn sphere_exit(r: f32, mu: f32, radius: f32) -> f32 {
    let d = r * r * (mu * mu - 1.0) + radius * radius;
    if (d < 0.0) { return -1.0; }
    return -r * mu + sqrt(d);
}
fn hits_ground(r: f32, mu: f32) -> bool {
    return mu < 0.0 && r * r * (mu * mu - 1.0) + EARTH * EARTH >= 0.0;
}

// Transmittance of the atmosphere from altitude h toward direction cosine mu (to space).
fn transmittance_to_space(h: f32, mu: f32) -> vec3<f32> {
    let r = EARTH + max(h, 1.0);
    if (hits_ground(r, mu)) { return vec3<f32>(0.0); }
    let len = sphere_exit(r, mu, TOP);
    var depth = vec3<f32>(0.0);
    let n = 24;
    let dt = len / f32(n);
    for (var i = 0; i < n; i++) {
        let t = (f32(i) + 0.5) * dt;
        let ri = sqrt(r * r + t * t + 2.0 * r * mu * t);
        depth += media(ri - EARTH).extinction * dt;
    }
    return exp(-depth);
}

// The sky-view table: azimuth from the sun (0..π, the sky being symmetric about the sun's
// plane) along u, elevation along v, packed nonlinearly to resolve the horizon.
fn sky_uv(dir: vec3<f32>, sun: vec3<f32>) -> vec2<f32> {
    let elevation = asin(clamp(dir.z, -1.0, 1.0));
    let v = 0.5 + 0.5 * sign(elevation) * sqrt(abs(elevation) / (0.5 * PI));
    let a = normalize(vec2<f32>(dir.x, dir.y) + vec2<f32>(1e-6, 0.0));
    let s = normalize(vec2<f32>(sun.x, sun.y) + vec2<f32>(1e-6, 0.0));
    let u = acos(clamp(dot(a, s), -1.0, 1.0)) / PI;
    return vec2<f32>(u, v);
}

fn sky_direction(uv: vec2<f32>, sun: vec3<f32>) -> vec3<f32> {
    let x = 2.0 * uv.y - 1.0;
    let elevation = sign(x) * x * x * 0.5 * PI;
    let s = normalize(vec2<f32>(sun.x, sun.y) + vec2<f32>(1e-6, 0.0));
    let az = uv.x * PI;
    let h = vec2<f32>(s.x * cos(az) - s.y * sin(az), s.x * sin(az) + s.y * cos(az));
    return vec3<f32>(h * cos(elevation), sin(elevation));
}

// Extinction (1/m) of the water in the air: droplets and ice crystals, 3 W / (2 ρ r) for a
// water content W (kg/m³) in spheres of effective radius r and density ρ: cloud droplets of
// 10 µm, ice crystals of 30 µm, raindrops of 0.5 mm, snowflakes of 1 mm at 100 kg/m³.
fn cloud_extinction(content: f32, liquid: f32) -> f32 {
    return content * mix(1.5 / (917.0 * 30e-6), 1.5 / (1000.0 * 10e-6), liquid);
}
fn precipitation_extinction(content: f32, rain: f32) -> f32 {
    return content * mix(1.5 / (100.0 * 1e-3), 1.5 / (1000.0 * 0.5e-3), rain);
}

// Share of the light falling on a cloud of optical depth tau that it lets through, directly or
// scattered: two-stream, conservative, for an asymmetry of 0.85.
fn cloud_transmittance(tau: f32) -> f32 {
    return 1.0 / (1.0 + 0.75 * (1.0 - 0.85) * tau);
}

// Reference air density at altitude z, exponential through the box.
fn air_density(z: f32) -> f32 {
    return frame.box_max.w * exp(-(z - frame.box_min.z) / frame.air.x);
}

// Haze between the eye and a point at distance s along dir: (transmittance, in-scattering).
fn aerial(dir: vec3<f32>, s: f32, sky: vec3<f32>) -> array<vec3<f32>, 2> {
    let h = 0.5 * (frame.eye.z + frame.eye.z + dir.z * s);
    let m = media(h);
    let t = exp(-m.extinction * s * 1.6);
    return array<vec3<f32>, 2>(t, sky * (1.0 - t));
}

fn hash(p: vec2<u32>) -> f32 {
    var h = p.x * 1664525u + p.y * 1013904223u;
    h ^= h >> 16u;
    h *= 2246822519u;
    h ^= h >> 13u;
    h *= 3266489917u;
    h ^= h >> 16u;
    return f32(h) / 4294967296.0;
}
