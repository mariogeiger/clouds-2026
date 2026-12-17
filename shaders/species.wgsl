// species.wgsl: the plants of the forest, and where each can live.
//
// One stand of STAND plants of a kind at most per cell of the ecology grid, all of an age:
// Norway spruce in the valleys, larch and Swiss stone pine (arolla) up to the treeline,
// alpenrose and juniper scrub above it, as on the slopes around Zermatt. Each needs warmth,
// water and ground it can hold: the summer air temperature the simulation gives at its
// altitude, the precipitation of the climate and of the simulated weather, and a slope gentle
// enough for soil. The thresholds are calibrated so that under the default sounding the
// treeline lies near 2300 m, as it does around Zermatt.

struct Species {
    t_min: f32,      // coldest summer air it grows in (°C)
    t_max: f32,      // warmest, above which the trees below crowd it out (°C)
    water: f32,      // least yearly precipitation it lives on (mm)
    slope: f32,      // steepest ground it holds on (rise over run)
    growth: f32,     // height gained a year when thriving (m)
    tallest: f32,    // height it tops out at (m)
    mature: f32,     // height from which it bears seed (m)
    fecundity: f32,  // seedlings it establishes a year around it, when thriving
    reach: f32,      // mean distance its seeds travel (m)
    crown: f32,      // crown radius over height
    color: vec3<f32>,
}

const NONE: u32 = 0u;
const SPRUCE: u32 = 1u;
const LARCH: u32 = 2u;
const AROLLA: u32 = 3u;
const SCRUB: u32 = 4u;
const KINDS: u32 = 4u;
const STAND: u32 = 3u;

fn species(k: u32) -> Species {
    switch k {
        case 1u: { return Species(8.2, 99.0, 600.0, 0.75, 0.45, 35.0, 4.0, 0.6, 40.0, 0.22, vec3<f32>(0.016, 0.030, 0.016)); }
        case 2u: { return Species(6.2, 99.0, 450.0, 0.85, 0.55, 30.0, 3.0, 0.5, 60.0, 0.28, vec3<f32>(0.030, 0.055, 0.022)); }
        case 3u: { return Species(5.8, 10.0, 450.0, 0.85, 0.25, 22.0, 4.0, 0.3, 400.0, 0.32, vec3<f32>(0.020, 0.036, 0.020)); }
        default: { return Species(2.7, 7.5, 300.0, 1.1, 0.08, 1.0, 0.3, 0.8, 25.0, 2.5, vec3<f32>(0.040, 0.050, 0.025)); }
    }
}

// How well species k thrives, 0 to 1, in summer air of t_c (°C) with `water` mm a year, on
// ground of slope `slope`, below the perennial snow (`snowy` 1 on it).
fn suitability(k: u32, t_c: f32, water: f32, slope: f32, snowy: f32) -> f32 {
    let s = species(k);
    let warm = smoothstep(s.t_min - 0.6, s.t_min + 0.6, t_c) * (1.0 - smoothstep(s.t_max, s.t_max + 2.0, t_c));
    let wet = smoothstep(s.water - 120.0, s.water + 120.0, water);
    let hold = 1.0 - smoothstep(s.slope - 0.1, s.slope + 0.1, slope);
    return warm * wet * hold * (1.0 - snowy);
}

// Share of a cell of edge `cell` (m) a stand of species k and height h shades from above.
fn crown_cover(k: u32, h: f32, cell: f32) -> f32 {
    if (k == NONE) { return 0.0; }
    let r = species(k).crown * h;
    return min(f32(STAND) * 3.14159 * r * r / (cell * cell), 1.0);
}
