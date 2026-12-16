// advect_air.wgsl: the air's scalars carried by the wind, precipitation falling through it.
//
// θl and qt are carried by the wind alone; precipitation qr also falls at its terminal
// speed. Under the lid the sponge relaxes them toward the sounding.

@group(0) @binding(7) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(16, 4, 4)
fn advect_air(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= grid.n) || !is_air(id.x, id.y, id.z)) { return; }
    let c = at(id.x, id.y, id.z);
    let l = layers[id.z];
    let here = air[c];
    let p = vec3<f32>(id) + 0.5;
    let dep = departure(p);
    var a = air_at(dep);
    let fall = fall_speed(here.z, l.rho, layers[0].rho, here.w) * grid.dt / grid.d;
    a.z = air_at(dep + vec3<f32>(0.0, 0.0, fall)).z;
    let damp = grid.dt * l.damp;
    a.x = (a.x + damp * l.thl) / (1.0 + damp);
    a.y = (a.y + damp * l.qt) / (1.0 + damp);
    a.z = a.z / (1.0 + damp);
    out[c] = a;
}

// The state of rest: the sounding in every cell, `out` bound to the air itself.
@compute @workgroup_size(16, 4, 4)
fn rest_air(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= grid.n)) { return; }
    out[at(id.x, id.y, id.z)] = inflow_air(f32(id.z) + 0.5);
}
