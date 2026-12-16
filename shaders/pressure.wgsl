// pressure.wgsl: a geometric multigrid for the anelastic pressure, cell-centred, finite-volume.
//
// The projection makes the wind satisfy mass conservation ∇·(ρ0 u) = 0 by u ← u* − ∇ψ, where
// ψ (m²/s) solves Σ_faces G_f (ψ_c − ψ_neighbour) = s_c, lengths in units of the finest cell:
// G_f = A_f / gap_f, the face's open area times ρ0 over the distance between the centres it
// separates, and s_c = −d ∇·(ρ0 u*) integrated over the cell. ψ = 0 on the outflow face, half
// a cell beyond the last centre. The operator is symmetric and positive definite.
//
// Each coarser level pairs the cells of the one below along every axis; when a count is odd
// the last cell has one child only and is narrower. Every level is the same finite-volume
// equation on its own cells: open areas add up (coarsen.wgsl), gaps follow from the widths,
// sources add up. One V-cycle smooths with red-black Gauss–Seidel, restricts the residual,
// and adds back the coarse correction interpolated trilinearly between the true centres. A
// header, pressure_fine.wgsl or pressure_coarse.wgsl, gives the level's open areas.

struct Level {
    n: vec3<u32>,     // cells of this level
    color: u32,       // the cells (i + j + k) % 2 == color that the smoother updates
    nc: vec3<u32>,    // cells of the next coarser level
    scale: u32,       // width of this level's cells in finest cells, 2^level, the last aside
    n0: vec3<u32>,    // cells of the finest level
    _pad: u32,
}

@group(0) @binding(3) var<uniform> level: Level;
@group(0) @binding(7) var<storage, read_write> x: array<f32>;
@group(0) @binding(8) var<storage, read> b: array<f32>;
@group(0) @binding(9) var<storage, read_write> coarse: array<f32>;
@group(0) @binding(10) var<storage, read_write> coarse_x: array<f32>;
@group(0) @binding(14) var<storage, read> coarse_active: array<f32>;

fn idx(i: u32, j: u32, k: u32) -> u32 { return (k * level.n.y + j) * level.n.x + i; }
fn idx_coarse(i: u32, j: u32, k: u32) -> u32 { return (k * level.nc.y + j) * level.nc.x + i; }

// Width, in finest cells, of cell i of a level of n cells and scale s along an axis of n0:
// every cell is s wide but the last, which holds what remains.
fn width(i: u32, n: u32, s: u32, n0: u32) -> f32 {
    return f32(select(s, n0 - s * (n - 1u), i + 1u == n));
}
fn centre(i: u32, n: u32, s: u32, n0: u32) -> f32 { return f32(s * i) + 0.5 * width(i, n, s, n0); }

// Distance between the centres the face i separates (cells i − 1 and i); for the far face
// i = n, from the last centre to the face.
fn gap(i: u32, n: u32, n0: u32) -> f32 {
    let s = level.scale;
    if (i == n) { return 0.5 * width(n - 1u, n, s, n0); }
    return 0.5 * (width(i - 1u, n, s, n0) + width(i, n, s, n0));
}

fn gx(i: u32, j: u32, k: u32) -> f32 {
    let a = ax(i, j, k);
    return select(0.0, a / gap(i, level.n.x, level.n0.x), a > 0.0);
}
fn gy(i: u32, j: u32, k: u32) -> f32 {
    let a = ay(i, j, k);
    return select(0.0, a / gap(j, level.n.y, level.n0.y), a > 0.0);
}
fn gz(i: u32, j: u32, k: u32) -> f32 {
    let a = az(i, j, k);
    return select(0.0, a / gap(k, level.n.z, level.n0.z), a > 0.0);
}

// (Σ G_f, Σ G_f ψ_neighbour) of cell (i, j, k); the outflow face's neighbour is ψ = 0.
fn neighbours(i: u32, j: u32, k: u32) -> vec2<f32> {
    let n = level.n;
    var diag = 0.0;
    var sum = 0.0;
    let w = gx(i, j, k);
    diag += w;
    if (i > 0u) { sum += w * x[idx(i - 1u, j, k)]; }
    let e = gx(i + 1u, j, k);
    diag += e;
    if (i + 1u < n.x) { sum += e * x[idx(i + 1u, j, k)]; }
    let s = gy(i, j, k);
    diag += s;
    if (j > 0u) { sum += s * x[idx(i, j - 1u, k)]; }
    let nn = gy(i, j + 1u, k);
    diag += nn;
    if (j + 1u < n.y) { sum += nn * x[idx(i, j + 1u, k)]; }
    let dn = gz(i, j, k);
    diag += dn;
    if (k > 0u) { sum += dn * x[idx(i, j, k - 1u)]; }
    let up = gz(i, j, k + 1u);
    diag += up;
    if (k + 1u < n.z) { sum += up * x[idx(i, j, k + 1u)]; }
    return vec2<f32>(diag, sum);
}

@compute @workgroup_size(16, 4, 4)
fn relax(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.y;
    let k = id.z;
    let i = 2u * id.x + ((j + k + level.color) & 1u);
    if (i >= level.n.x || j >= level.n.y || k >= level.n.z) { return; }
    let a = neighbours(i, j, k);
    if (a.x > 0.0) { x[idx(i, j, k)] = (b[idx(i, j, k)] + a.y) / a.x; }
}

// The residual s − Aψ summed over each coarse cell's children: the coarse source. The coarse
// solution starts from 0.
@compute @workgroup_size(16, 4, 4)
fn restrict_residual(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= level.nc)) { return; }
    var r = 0.0;
    for (var o = 0u; o < 8u; o++) {
        let f = 2u * id + vec3<u32>(o & 1u, (o >> 1u) & 1u, o >> 2u);
        if (all(f < level.n)) {
            let a = neighbours(f.x, f.y, f.z);
            if (a.x > 0.0) { r += b[idx(f.x, f.y, f.z)] - (a.x * x[idx(f.x, f.y, f.z)] - a.y); }
        }
    }
    let c = idx_coarse(id.x, id.y, id.z);
    coarse[c] = r;
    coarse_x[c] = 0.0;
}

// Along one axis: the coarse cell a fine cell f leans toward besides its parent (−1 for none),
// and the weight of that other one, from the true centres. Past the far end lies the mirror
// image of the last coarse cell (index n), whose value is the opposite of the last's.
struct Lean { other: i32, t: f32 }

fn lean(f: u32, nf: u32, nc: u32, n0: u32, far_mirror: bool) -> Lean {
    let s = level.scale;
    let p = f / 2u;
    let xf = centre(f, nf, s, n0);
    let xp = centre(p, nc, 2u * s, n0);
    if (abs(xf - xp) < 1e-3) { return Lean(-1, 0.0); }
    var o: i32;
    var xo: f32;
    if (xf > xp) {
        o = i32(p) + 1;
        if (u32(o) < nc) {
            xo = centre(u32(o), nc, 2u * s, n0);
        } else {
            if (!far_mirror) { return Lean(-1, 0.0); }
            xo = 2.0 * f32(n0) - xp;
        }
    } else {
        o = i32(p) - 1;
        if (o < 0) { return Lean(-1, 0.0); }
        xo = centre(u32(o), nc, 2u * s, n0);
    }
    return Lean(o, abs(xf - xp) / abs(xo - xp));
}

@compute @workgroup_size(16, 4, 4)
fn add_correction(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= level.n) || !is_active(id.x, id.y, id.z)) { return; }
    let n = level.n;
    let nc = level.nc;
    let parent = id / 2u;
    let lx = lean(id.x, n.x, nc.x, level.n0.x, true);
    let ly = lean(id.y, n.y, nc.y, level.n0.y, false);
    let lz = lean(id.z, n.z, nc.z, level.n0.z, false);
    var sum = 0.0;
    var weight = 0.0;
    for (var o = 0u; o < 8u; o++) {
        let s = vec3<bool>((o & 1u) != 0u, (o & 2u) != 0u, (o & 4u) != 0u);
        if ((s.x && lx.other < 0) || (s.y && ly.other < 0) || (s.z && lz.other < 0)) { continue; }
        let w = select(1.0 - lx.t, lx.t, s.x) * select(1.0 - ly.t, ly.t, s.y) * select(1.0 - lz.t, lz.t, s.z);
        var q = vec3<u32>(select(parent.x, u32(lx.other), s.x), select(parent.y, u32(ly.other), s.y), select(parent.z, u32(lz.other), s.z));
        var sign = 1.0;
        if (q.x == nc.x) {
            q.x = nc.x - 1u;
            sign = -1.0;
        }
        let c = idx_coarse(q.x, q.y, q.z);
        if (coarse_active[c] > 0.0) {
            sum += w * sign * coarse[c];
            weight += w;
        }
    }
    if (weight > 0.0) { x[idx(id.x, id.y, id.z)] += sum / weight; }
}

// 1 where a cell of this level takes part in the equation, 0 where it is all rock.
@compute @workgroup_size(16, 4, 4)
fn mark_active(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= level.n)) { return; }
    coarse[idx(id.x, id.y, id.z)] = select(0.0, 1.0, is_active(id.x, id.y, id.z));
}

// The residual s − Aψ of every cell into `coarse`, for diagnostics.
@compute @workgroup_size(16, 4, 4)
fn residual(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id >= level.n)) { return; }
    let a = neighbours(id.x, id.y, id.z);
    let c = idx(id.x, id.y, id.z);
    coarse[c] = select(0.0, b[c] - (a.x * x[c] - a.y), a.x > 0.0);
}
