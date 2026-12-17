// pressure_fine.wgsl: the finest level's faces, from the terrain (common.wgsl). Its cells are
// all one wide: a face's conductance is its open area times ρ0 over a gap of one cell, of half
// a cell at the outflow face.

fn ax(i: u32, j: u32, k: u32) -> f32 { return coef_x(i, j, k); }
fn ay(i: u32, j: u32, k: u32) -> f32 { return coef_y(i, j, k); }
fn az(i: u32, j: u32, k: u32) -> f32 { return coef_z(i, j, k); }
fn is_active(i: u32, j: u32, k: u32) -> bool { return is_air(i, j, k); }

// coef_x, coef_y and coef_z of the six faces, from the five columns' floors.
fn conductances(i: u32, j: u32, k: u32) -> Faces {
    let n = grid.n;
    if (!is_air(i, j, k)) { return Faces(); }
    let rho = layers[k].rho;
    let west = i > 0u && is_air(i - 1u, j, k);
    let south = j > 0u && is_air(i, j - 1u, k);
    let east = i + 1u == n.x || is_air(i + 1u, j, k);
    let north = j + 1u < n.y && is_air(i, j + 1u, k);
    let below = k > floor_at(i, j);
    let above = k + 1u < n.z;
    let outflow = select(1.0, 2.0, i + 1u == n.x);
    return Faces(
        vec3<f32>(select(0.0, rho, west), select(0.0, rho, south), select(0.0, layers[k].rho_w, below)),
        vec3<f32>(select(0.0, outflow * rho, east), select(0.0, rho, north), select(0.0, layers[min(k + 1u, n.z - 1u)].rho_w, above)),
    );
}
