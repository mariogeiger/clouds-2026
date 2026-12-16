// common.wgsl: the box, its reference layers and its rock floor, for every kernel of the air.
//
// Cell (i, j, k) is the cube [i, i+1] × [j, j+1] × [k, k+1] in units of the edge d; x runs
// downwind, y across, z up. The velocity lives on faces, a staggered (MAC) grid: u[i, j, k] on
// the face x = i, v on y = j, w on z = k, so u has nx+1 faces along x, v ny+1 along y and w
// nz+1 along z. The air's scalars live at cell centres, packed as (θl, qt, qr, T). A column's
// floor counts its rock cells: cell (i, j, k) is air when k >= floor(i, j).
//
// Boundaries: the wind enters through x = 0 with the sounding's profile, leaves through
// x = nx where the pressure is held at its reference; y = 0 and y = ny are free-slip walls, the
// ground and the lid z = nz are closed.

struct Grid {
    n: vec3<u32>,         // cells along x, y, z
    step: u32,            // steps taken
    d: f32,               // edge of a cell (m)
    dt: f32,              // time step (s)
    z0: f32,              // altitude of the box floor (m)
    time: f32,            // simulated time (s)
    sponge: f32,          // width of the outflow sponge (cells)
    sponge_rate: f32,     // its rate at the outflow (1/s)
    drag: f32,            // surface drag coefficient
    heat: f32,            // sensible heat flux from the ground (W/m²) at full sun
    sun: vec4<f32>,       // xyz: unit vector toward the sun; w: its irradiance (W/m²)
}

struct Layer {
    rho: f32,     // reference density at the centre of the layer (kg/m³)
    rho_w: f32,   // reference density on the face below the layer (kg/m³)
    exner: f32,   // Exner function Π0 = (p0 / p00)^(Rd/cp)
    p: f32,       // reference pressure (Pa)
    thv: f32,     // reference virtual potential temperature θv0 (K)
    t: f32,       // reference temperature (K)
    u: f32,       // inflow wind (m/s)
    thl: f32,     // inflow liquid-water potential temperature (K)
    qt: f32,      // inflow total water (kg/kg)
    damp: f32,    // rate of the Rayleigh sponge under the lid (1/s)
    _a: f32,
    _b: f32,
}

const MAX_LAYERS: u32 = 512u;

@group(0) @binding(0) var<uniform> grid: Grid;
@group(0) @binding(1) var<uniform> layers: array<Layer, MAX_LAYERS>;
@group(0) @binding(2) var<storage, read> floors: array<u32>;

fn at(i: u32, j: u32, k: u32) -> u32 { return (k * grid.n.y + j) * grid.n.x + i; }
fn at_u(i: u32, j: u32, k: u32) -> u32 { return (k * grid.n.y + j) * (grid.n.x + 1u) + i; }
fn at_v(i: u32, j: u32, k: u32) -> u32 { return (k * (grid.n.y + 1u) + j) * grid.n.x + i; }
fn at_w(i: u32, j: u32, k: u32) -> u32 { return (k * grid.n.y + j) * grid.n.x + i; }

fn floor_at(i: u32, j: u32) -> u32 { return floors[j * grid.n.x + i]; }
fn is_air(i: u32, j: u32, k: u32) -> bool { return k >= floor_at(i, j); }

// The faces' weights in mass conservation and in the pressure equation: the reference density
// where the face is open to flow driven by pressure, 0 where it is shut (rock, walls, the
// ground, the lid) or where the flow is prescribed (the inflow face). The outflow face is open,
// the pressure held at 0 on it.
fn coef_x(i: u32, j: u32, k: u32) -> f32 {
    if (i == 0u) { return 0.0; }
    if (i == grid.n.x) { return select(0.0, layers[k].rho, is_air(i - 1u, j, k)); }
    return select(0.0, layers[k].rho, is_air(i - 1u, j, k) && is_air(i, j, k));
}
fn coef_y(i: u32, j: u32, k: u32) -> f32 {
    if (j == 0u || j == grid.n.y) { return 0.0; }
    return select(0.0, layers[k].rho, is_air(i, j - 1u, k) && is_air(i, j, k));
}
fn coef_z(i: u32, j: u32, k: u32) -> f32 {
    if (k == 0u || k == grid.n.z) { return 0.0; }
    return select(0.0, layers[k].rho_w, is_air(i, j, k - 1u));
}

// A reference quantity at height z (cell units, z = k + 0.5 at the centre of layer k),
// linear between layers.
fn layer_mix(z: f32) -> vec2<f32> {
    let c = clamp(z - 0.5, 0.0, f32(grid.n.z - 1u));
    let k = min(u32(c), grid.n.z - 2u);
    return vec2<f32>(f32(k), c - f32(k));
}
fn inflow_air(z: f32) -> vec4<f32> {
    let m = layer_mix(z);
    let a = layers[u32(m.x)];
    let b = layers[u32(m.x) + 1u];
    return vec4<f32>(mix(a.thl, b.thl, m.y), mix(a.qt, b.qt, m.y), 0.0, mix(a.t, b.t, m.y));
}
