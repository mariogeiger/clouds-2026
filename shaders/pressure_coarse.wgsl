// pressure_coarse.wgsl: a coarser level's open areas times ρ0, read from the arrays
// coarsen.wgsl filled, laid out as u, v and w are on the finest grid.

@group(0) @binding(4) var<storage, read> wx: array<f32>;
@group(0) @binding(5) var<storage, read> wy: array<f32>;
@group(0) @binding(6) var<storage, read> wz: array<f32>;

fn ax(i: u32, j: u32, k: u32) -> f32 { return wx[(k * level.n.y + j) * (level.n.x + 1u) + i]; }
fn ay(i: u32, j: u32, k: u32) -> f32 { return wy[(k * (level.n.y + 1u) + j) * level.n.x + i]; }
fn az(i: u32, j: u32, k: u32) -> f32 { return wz[(k * level.n.y + j) * level.n.x + i]; }
fn is_active(i: u32, j: u32, k: u32) -> bool {
    return ax(i, j, k) + ax(i + 1u, j, k) + ay(i, j, k) + ay(i, j + 1u, k) + az(i, j, k) + az(i, j, k + 1u) > 0.0;
}

// The open areas over the gaps between centres (pressure.wgsl).
fn conductances(i: u32, j: u32, k: u32) -> Faces {
    return Faces(vec3<f32>(gx(i, j, k), gy(i, j, k), gz(i, j, k)), vec3<f32>(gx(i + 1u, j, k), gy(i, j + 1u, k), gz(i, j, k + 1u)));
}
