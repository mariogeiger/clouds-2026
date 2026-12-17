// advect_air.wgsl: the air's scalars carried by the wind, precipitation falling through it,
// and what then condenses, precipitates and lands (microphysics.wgsl), in one pass from the
// air of the step's start into the other buffer of the air.
//
// θl and qt are carried by the wind alone; precipitation qr also falls at its terminal
// speed. Under the lid the sponge relaxes them toward the sounding.

@group(0) @binding(7) var<storage, read_write> out: array<vec4<f32>>;

// The air carried over the step to the centre of cell `id`.
fn carried(id: vec3<u32>) -> vec4<f32> {
    let l = layers[id.z];
    let here = air[at(id.x, id.y, id.z)];
    let p = vec3<f32>(id) + 0.5;
    let dep = departure(p);
    var a = air_at(dep);
    let fall = fall_speed(here.z, l.rho, layers[0].rho, here.w) * grid.dt / grid.d;
    a.z = air_at(dep + vec3<f32>(0.0, 0.0, fall)).z;
    let damp = grid.dt * l.damp;
    a.x = (a.x + damp * l.thl) / (1.0 + damp);
    a.y = (a.y + damp * l.qt) / (1.0 + damp);
    a.z = a.z / (1.0 + damp);
    return a;
}

@compute @workgroup_size(16, 4, 4)
fn advect_air(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= grid.n)) { return; }
    let floor = floor_at(id.x, id.y);
    let c = at(id.x, id.y, id.z);
    if (id.z < floor) {
        out[c] = rock(id, carried(vec3<u32>(id.x, id.y, floor)));
    } else {
        out[c] = microphysics(id, carried(id));
    }
}

// The state of rest: the sounding in every cell, `out` bound to the air itself.
@compute @workgroup_size(16, 4, 4)
fn rest_air(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= grid.n)) { return; }
    out[at(id.x, id.y, id.z)] = inflow_air(f32(id.z) + 0.5);
}
