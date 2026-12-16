// advect_wind.wgsl: the wind carried by itself, and the forces of a step but pressure.
//
// Each face's velocity is advected, then pushed by buoyancy (w only), slowed by drag on the
// lowest air above the ground and relaxed by the sponges, under the lid toward the inflow
// wind and, for the horizontal wind, before the outflow too. The pressure comes after, in the
// projection. Shut faces get 0, the inflow face the sounding's wind.

@group(0) @binding(7) var<storage, read_write> out: array<f32>;

// Implicit surface drag over a step on a face of the lowest air layer: du/dt = −Cd |u| u / d.
fn dragged(x: f32) -> f32 {
    return x / (1.0 + grid.dt * grid.drag * abs(x) / grid.d);
}

fn relaxed(x: f32, target_: f32, rate: f32) -> f32 {
    return (x + grid.dt * rate * target_) / (1.0 + grid.dt * rate);
}

@compute @workgroup_size(16, 4, 4)
fn advect_u(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = grid.n;
    let i = id.x;
    let j = id.y;
    let k = id.z;
    if (i > n.x || j >= n.y || k >= n.z) { return; }
    let f = at_u(i, j, k);
    let l = layers[k];
    if (i == 0u) {
        out[f] = select(0.0, l.u, is_air(0u, j, k));
        return;
    }
    if (coef_x(i, j, k) == 0.0) {
        out[f] = 0.0;
        return;
    }
    let p = vec3<f32>(f32(i), f32(j) + 0.5, f32(k) + 0.5);
    var x = sample_u(departure(p) - vec3<f32>(0.0, 0.5, 0.5));
    x = relaxed(x, l.u, l.damp + outflow_damp(f32(i)));
    if (k == max(floor_at(i - 1u, j), floor_at(min(i, n.x - 1u), j))) { x = dragged(x); }
    out[f] = x;
}

@compute @workgroup_size(16, 4, 4)
fn advect_v(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = grid.n;
    let i = id.x;
    let j = id.y;
    let k = id.z;
    if (i >= n.x || j > n.y || k >= n.z) { return; }
    let f = at_v(i, j, k);
    if (coef_y(i, j, k) == 0.0) {
        out[f] = 0.0;
        return;
    }
    let p = vec3<f32>(f32(i) + 0.5, f32(j), f32(k) + 0.5);
    var x = sample_v(departure(p) - vec3<f32>(0.5, 0.0, 0.5));
    x = relaxed(x, 0.0, layers[k].damp + outflow_damp(f32(i) + 0.5));
    if (k == max(floor_at(i, j - 1u), floor_at(i, j))) { x = dragged(x); }
    out[f] = x;
}

@compute @workgroup_size(16, 4, 4)
fn advect_w(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = grid.n;
    let i = id.x;
    let j = id.y;
    let k = id.z;
    if (i >= n.x || j >= n.y || k > n.z) { return; }
    let f = at_w(i, j, k);
    if (coef_z(i, j, k) == 0.0) {
        out[f] = 0.0;
        return;
    }
    let p = vec3<f32>(f32(i) + 0.5, f32(j) + 0.5, f32(k));
    var x = sample_w(departure(p) - vec3<f32>(0.5, 0.5, 0.0));
    let below = buoyancy(air[at(i, j, k - 1u)], layers[k - 1u]);
    let above = buoyancy(air[at(i, j, k)], layers[k]);
    x += grid.dt * 0.5 * (below + above);
    let damp = 0.5 * (layers[k - 1u].damp + layers[k].damp);
    x = relaxed(x, 0.0, damp + outflow_damp(f32(i) + 0.5));
    out[f] = x;
}
