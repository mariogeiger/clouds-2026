// ecology.wgsl: the forest lives: stands grow, seed, and die, in the climate the simulated
// air makes.
//
// A cell of the ecology grid holds a stand of one species of species.wgsl, or none:
// (species, height in m, vigour 0..1, wetness), wetness being the simulated precipitation
// (mm/h) the cell has seen of late. Each update stands for `years` ecological years: a stand's
// vigour tends to how well it suits its cell, it grows the more vigorous it is, and it dies at
// random, the more often the weaker or the older it is. An empty cell may catch a seed: from a
// mature stand around it, upwind most likely, as wind carries the seeds of spruce, larch and
// scrub; from an arolla up to 600 m away, as the nutcrackers that cache its seeds do; or,
// rarely, from beyond. The weather counts through the air temperature at the ground, against
// the sounding's, and through the precipitation that falls.
//
// cover then gives the atmosphere the share of each column's ground under crowns, through
// which the forest breathes moisture into the air (microphysics.wgsl).

struct Eco {
    n: u32,          // cells a side
    cell: f32,       // their edge (m)
    years: f32,      // ecological years this update
    seed: u32,       // changes every update
    rain: f32,       // precipitation of the climate (mm a year), besides the simulated weather's
    snow_line: f32,  // altitude above which snow lies all year (m)
    weather: f32,    // 1 once the simulated weather counts, 0 while the forest is first grown
    _pad: f32,
}

@group(0) @binding(3) var<uniform> eco: Eco;
@group(0) @binding(4) var<storage, read> site: array<vec4<f32>>;   // altitude (m), slope, southness
@group(0) @binding(5) var<storage, read> ground: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> forest: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> cover: array<f32>;

fn random(c: u32, salt: u32) -> f32 {
    var h = c * 747796405u + eco.seed * 2891336453u + salt * 1181783497u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h) / 4294967296.0;
}

// Reference temperature (K) at altitude z (m), from the sounding's layers.
fn reference_t(z: f32) -> f32 {
    let m = layer_mix((z - grid.z0) / grid.d);
    return mix(layers[u32(m.x)].t, layers[u32(m.x) + 1u].t, m.y);
}

// The column of the atmosphere over box point p.
fn column(p: vec2<f32>) -> u32 {
    let c = min(vec2<u32>(max(p / grid.d, vec2<f32>(0.0))), grid.n.xy - vec2<u32>(1u));
    return c.y * grid.n.x + c.x;
}

struct Climate { t_c: f32, water: f32, slope: f32, snowy: f32 }

fn climate_at(c: u32, wet: f32) -> Climate {
    let s = site[c];
    let p = (vec2<f32>(f32(c % eco.n), f32(c / eco.n)) + 0.5) * eco.cell;
    let col = column(p);
    let g = ground[col];
    var anomaly = 0.0;
    if (eco.weather > 0.0 && g.w > 0.0) {
        let floor_z = grid.z0 + (f32(floors[col]) + 0.5) * grid.d;
        anomaly = clamp(g.w - reference_t(floor_z), -6.0, 6.0);
    }
    let t_c = reference_t(s.x) - 273.15 + 0.5 * anomaly + 1.5 * s.z;
    // A tenth of the year's hours wet as lately: the simulated weather's share of the year.
    let water = eco.rain * (1.0 - 0.3 * max(s.z, 0.0)) + 876.0 * wet;
    let snowy = smoothstep(eco.snow_line - 100.0, eco.snow_line + 100.0, s.x);
    return Climate(t_c, water, s.y, snowy);
}

@compute @workgroup_size(64)
fn ecology(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    if (c >= eco.n * eco.n) { return; }
    let years = eco.years;
    var st = forest[c];
    var k = u32(st.x + 0.5);
    var h = st.y;
    var v = st.z;
    var wet = st.w;
    let p = (vec2<f32>(f32(c % eco.n), f32(c / eco.n)) + 0.5) * eco.cell;
    if (eco.weather > 0.0) {
        wet += (ground[column(p)].z - wet) * min(years / 2.0, 1.0);
    }
    let here = climate_at(c, wet);
    if (k != NONE) {
        let s = species(k);
        let fit = suitability(k, here.t_c, here.water, here.slope, here.snowy);
        v += (fit - v) * min(years / 3.0, 1.0);
        h = max(h + s.growth * v * (1.0 - h / s.tallest) * years, 0.05);
        let mortality = 0.004 + 0.03 * smoothstep(0.9, 1.0, h / s.tallest) + 0.8 * max(0.35 - v, 0.0);
        if (random(c, 0u) < 1.0 - exp(-mortality * years)) {
            k = NONE;
            h = 0.0;
            v = 0.0;
        }
    } else {
        // A seed from a stand around: its distance exponential, 50 m on average, drifting 25 m
        // downwind (+x); or, one time in five, cached by a nutcracker within 600 m.
        let cached = random(c, 1u) < 0.2;
        var offset: vec2<f32>;
        var distance = 0.0;
        if (cached) {
            offset = (vec2<f32>(random(c, 2u), random(c, 3u)) * 2.0 - 1.0) * 600.0;
        } else {
            distance = -log(1.0 - 0.999 * random(c, 2u)) * 50.0;
            let a = 6.2831853 * random(c, 3u);
            offset = distance * vec2<f32>(cos(a), sin(a)) - vec2<f32>(25.0, 0.0);
        }
        let q = vec2<i32>(floor((p + offset) / eco.cell));
        if (all(q >= vec2<i32>(0)) && all(q < vec2<i32>(i32(eco.n)))) {
            let parent = forest[u32(q.y) * eco.n + u32(q.x)];
            let pk = u32(parent.x + 0.5);
            if (pk != NONE && (pk == AROLLA) == cached && parent.y >= species(pk).mature) {
                let s = species(pk);
                let fit = suitability(pk, here.t_c, here.water, here.slope, here.snowy);
                // The sampled distances fall off over 50 m; the species' seeds over its reach.
                let travel = select(min(exp(distance / 50.0 - distance / s.reach), 1.0), 1.0, cached);
                if (random(c, 4u) < s.fecundity * parent.z * fit * travel * years) {
                    k = pk;
                    h = 0.1;
                    v = 0.5 * fit;
                }
            }
        }
        if (k == NONE) {
            let kind = 1u + min(u32(random(c, 5u) * f32(KINDS)), KINDS - 1u);
            let fit = suitability(kind, here.t_c, here.water, here.slope, here.snowy);
            if (random(c, 6u) < 0.002 * fit * years) {
                k = kind;
                h = 0.1;
                v = 0.5 * fit;
            }
        }
    }
    forest[c] = vec4<f32>(f32(k), h, v, wet);
}

// The share of each column's ground under crowns.
@compute @workgroup_size(8, 8)
fn canopy(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= grid.n.xy)) { return; }
    let lo = vec2<u32>(floor(vec2<f32>(id.xy) * grid.d / eco.cell));
    let hi = min(vec2<u32>(ceil(vec2<f32>(id.xy + vec2<u32>(1u)) * grid.d / eco.cell)), vec2<u32>(eco.n));
    var sum = 0.0;
    var count = 0.0;
    for (var j = lo.y; j < hi.y; j++) {
        for (var i = lo.x; i < hi.x; i++) {
            let st = forest[j * eco.n + i];
            sum += crown_cover(u32(st.x + 0.5), st.y, eco.cell);
            count += 1.0;
        }
    }
    cover[id.y * grid.n.x + id.x] = sum / max(count, 1.0);
}
