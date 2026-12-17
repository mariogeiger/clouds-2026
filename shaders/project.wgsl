// project.wgsl: the divergence of the wind after the forces, and its removal.
//
// divergence: rhs = −d ∇·(ρ0 u*), the mass the cell would gain, for the pressure equation.
// project: u = u* − ∇ψ on every face the pressure acts on; the inflow keeps its prescribed
// wind and shut faces stay 0. ψ is 0 on the outflow face.
// project and rest also write the wind at the cells' centres, the mean of each pair of
// opposite faces, into a texture the transport samples to trace trajectories (advect.wgsl).

@group(0) @binding(3) var<storage, read> psi: array<f32>;
@group(0) @binding(4) var<storage, read> su: array<f32>;
@group(0) @binding(5) var<storage, read> sv: array<f32>;
@group(0) @binding(6) var<storage, read> sw: array<f32>;
@group(0) @binding(7) var<storage, read_write> u: array<f32>;
@group(0) @binding(8) var<storage, read_write> v: array<f32>;
@group(0) @binding(9) var<storage, read_write> w: array<f32>;
@group(0) @binding(10) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(11) var centred: texture_storage_3d<rgba16float, write>;

fn mass_change(i: u32, j: u32, k: u32) -> f32 {
    let r = layers[k].rho;
    return r * (su[at_u(i + 1u, j, k)] - su[at_u(i, j, k)] + sv[at_v(i, j + 1u, k)] - sv[at_v(i, j, k)])
        + layers[k + 1u].rho_w * sw[at_w(i, j, k + 1u)] - layers[k].rho_w * sw[at_w(i, j, k)];
}

@compute @workgroup_size(16, 4, 4)
fn divergence(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= grid.n)) { return; }
    rhs[checkered(id.x, id.y, id.z, grid.n)] = select(0.0, -grid.d * mass_change(id.x, id.y, id.z), is_air(id.x, id.y, id.z));
}

// ψ, and beyond the outflow the opposite of the last cell's: zero on the face.
fn psi_at(i: u32, j: u32, k: u32) -> f32 { return select(-psi[checkered(i - 1u, j, k, grid.n)], psi[checkered(i, j, k, grid.n)], i < grid.n.x); }

// The projected wind on the faces.
fn projected_u(i: u32, j: u32, k: u32) -> f32 {
    let f = at_u(i, j, k);
    if (i == 0u) { return su[f]; }
    return select(0.0, su[f] - (psi_at(i, j, k) - psi[checkered(i - 1u, j, k, grid.n)]) / grid.d, coef_x(i, j, k) > 0.0);
}
fn projected_v(i: u32, j: u32, k: u32) -> f32 {
    let f = at_v(i, j, k);
    return select(0.0, sv[f] - (psi[checkered(i, j, k, grid.n)] - psi[checkered(i, j - 1u, k, grid.n)]) / grid.d, coef_y(i, j, k) > 0.0);
}
fn projected_w(i: u32, j: u32, k: u32) -> f32 {
    let f = at_w(i, j, k);
    return select(0.0, sw[f] - (psi[checkered(i, j, k, grid.n)] - psi[checkered(i, j, k - 1u, grid.n)]) / grid.d, coef_z(i, j, k) > 0.0);
}

@compute @workgroup_size(16, 4, 4)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = grid.n;
    let i = id.x;
    let j = id.y;
    let k = id.z;
    if (i <= n.x && j < n.y && k < n.z) { u[at_u(i, j, k)] = projected_u(i, j, k); }
    if (i < n.x && j <= n.y && k < n.z) { v[at_v(i, j, k)] = projected_v(i, j, k); }
    if (i < n.x && j < n.y && k <= n.z) { w[at_w(i, j, k)] = projected_w(i, j, k); }
    if (all(id < n)) {
        let centre = vec3<f32>(
            projected_u(i, j, k) + projected_u(i + 1u, j, k),
            projected_v(i, j, k) + projected_v(i, j + 1u, k),
            projected_w(i, j, k) + projected_w(i, j, k + 1u),
        );
        textureStore(centred, id, vec4<f32>(0.5 * centre, 0.0));
    }
}

// After the projection: the mass change left in each cell (kg/m²/s), for diagnostics.
@compute @workgroup_size(16, 4, 4)
fn leftover(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= grid.n)) { return; }
    let r = layers[id.z].rho;
    let i = id.x;
    let j = id.y;
    let k = id.z;
    let m = r * (u[at_u(i + 1u, j, k)] - u[at_u(i, j, k)] + v[at_v(i, j + 1u, k)] - v[at_v(i, j, k)])
        + layers[k + 1u].rho_w * w[at_w(i, j, k + 1u)] - layers[k].rho_w * w[at_w(i, j, k)];
    rhs[checkered(i, j, k, grid.n)] = select(0.0, m, is_air(i, j, k));
}

// The state of rest: the sounding everywhere, its wind on every open face.
fn rest_u(i: u32, j: u32, k: u32) -> f32 {
    let open = select(coef_x(i, j, k) > 0.0, is_air(0u, j, k), i == 0u);
    return select(0.0, layers[k].u, open);
}

@compute @workgroup_size(16, 4, 4)
fn rest(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = grid.n;
    let i = id.x;
    let j = id.y;
    let k = id.z;
    if (i <= n.x && j < n.y && k < n.z) { u[at_u(i, j, k)] = rest_u(i, j, k); }
    if (i < n.x && j <= n.y && k < n.z) { v[at_v(i, j, k)] = 0.0; }
    if (i < n.x && j < n.y && k <= n.z) { w[at_w(i, j, k)] = 0.0; }
    if (all(id < n)) {
        textureStore(centred, id, vec4<f32>(0.5 * (rest_u(i, j, k) + rest_u(i + 1u, j, k)), 0.0, 0.0, 0.0));
    }
}
