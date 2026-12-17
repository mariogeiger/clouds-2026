// advect.wgsl: semi-Lagrangian transport by the wind on the staggered grid.
//
// A quantity at point p after a step is the quantity, before it, at the departure point of
// the air reaching p: the trajectory traced back over dt by the midpoint rule through the
// wind of the step's start, interpolated trilinearly from its faces. Positions are in cell
// units. advect_air.wgsl and advect_wind.wgsl add the fields each kernel moves.

@group(0) @binding(3) var<storage, read> u: array<f32>;
@group(0) @binding(4) var<storage, read> v: array<f32>;
@group(0) @binding(5) var<storage, read> w: array<f32>;
@group(0) @binding(6) var<storage, read> air: array<vec4<f32>>;
@group(0) @binding(8) var centred: texture_3d<f32>;
@group(0) @binding(9) var trilinear: sampler;

// Velocity at p, in cells per second.
fn velocity(p: vec3<f32>) -> vec3<f32> {
    return textureSampleLevel(centred, trilinear, p / vec3<f32>(grid.n), 0.0).xyz / grid.d;
}

fn departure(p: vec3<f32>) -> vec3<f32> {
    let mid = p - 0.5 * grid.dt * velocity(p);
    return p - grid.dt * velocity(mid);
}

// The air's scalars at point p (cell units): upwind of the inflow face, the sounding's.
fn air_at(p: vec3<f32>) -> vec4<f32> {
    let inside = sample_air(p - 0.5);
    let upwind = clamp(0.5 - p.x, 0.0, 1.0);
    return mix(inside, inflow_air(p.z), upwind);
}

// Rate (1/s) of the sponge that calms the flow before it leaves, rising as sin² over its width.
fn outflow_damp(x: f32) -> f32 {
    let s = clamp((x - (f32(grid.n.x) - grid.sponge)) / grid.sponge, 0.0, 1.0);
    let r = sin(1.5707963 * s);
    return grid.sponge_rate * r * r;
}
