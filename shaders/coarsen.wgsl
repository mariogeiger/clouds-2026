// coarsen.wgsl: the open areas times ρ0 of the next coarser level's faces, each the sum over
// the finer faces it covers (finer faces beyond the grid do not exist; the coarse far face of
// an odd count is the fine far face). Appended to a pressure header and pressure.wgsl.

@group(0) @binding(11) var<storage, read_write> out_x: array<f32>;
@group(0) @binding(12) var<storage, read_write> out_y: array<f32>;
@group(0) @binding(13) var<storage, read_write> out_z: array<f32>;

fn fine_x(i: u32, j: u32, k: u32) -> f32 { return select(0.0, ax(i, j, k), j < level.n.y && k < level.n.z); }
fn fine_y(i: u32, j: u32, k: u32) -> f32 { return select(0.0, ay(i, j, k), i < level.n.x && k < level.n.z); }
fn fine_z(i: u32, j: u32, k: u32) -> f32 { return select(0.0, az(i, j, k), i < level.n.x && j < level.n.y); }

@compute @workgroup_size(16, 4, 4)
fn coarsen(@builtin(global_invocation_id) id: vec3<u32>) {
    let m = level.nc;
    let f = 2u * id;
    if (id.x <= m.x && id.y < m.y && id.z < m.z) {
        let i = min(f.x, level.n.x);
        out_x[(id.z * m.y + id.y) * (m.x + 1u) + id.x] = (fine_x(i, f.y, f.z) + fine_x(i, f.y + 1u, f.z)
            + fine_x(i, f.y, f.z + 1u) + fine_x(i, f.y + 1u, f.z + 1u));
    }
    if (id.x < m.x && id.y <= m.y && id.z < m.z) {
        let j = min(f.y, level.n.y);
        out_y[(id.z * (m.y + 1u) + id.y) * m.x + id.x] = (fine_y(f.x, j, f.z) + fine_y(f.x + 1u, j, f.z)
            + fine_y(f.x, j, f.z + 1u) + fine_y(f.x + 1u, j, f.z + 1u));
    }
    if (id.x < m.x && id.y < m.y && id.z <= m.z) {
        let k = min(f.z, level.n.z);
        out_z[(id.z * m.y + id.y) * m.x + id.x] = (fine_z(f.x, f.y, k) + fine_z(f.x + 1u, f.y, k)
            + fine_z(f.x, f.y + 1u, k) + fine_z(f.x + 1u, f.y + 1u, k));
    }
}
