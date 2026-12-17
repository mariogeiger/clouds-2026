// canopy.wgsl: the forest as the drawing passes see it: the live stands of the ecology grid in
// the box (ecology.wgsl), and beyond the box the stands its climate would grow, so that the
// forest runs on past the walls.

struct Stand { kind: u32, height: f32, vigour: f32, cover: f32 }

// A tree to draw (trees_cull.wgsl, trees.wgsl): its foot (m) and height (m); its colour, and
// its species plus half a fraction of a turn it is rotated by.
struct Tree { place: vec4<f32>, look: vec4<f32> }

fn cell_hash(c: vec2<i32>, salt: u32) -> f32 {
    return hash(vec2<u32>(c + vec2<i32>(65536)) + vec2<u32>(salt * 7919u, salt * 104729u));
}

// The climate at altitude z (m) on ground of slope `slope` facing south by `south`, as the
// ecology reckons it from the sounding alone: summer air (°C), precipitation (mm), snow.
fn climate_here(z: f32, slope: f32, south: f32) -> vec3<f32> {
    let t_c = frame.climate.x + frame.climate.y * (z - 2000.0) + 1.5 * south;
    let water = frame.climate.z * (1.0 - 0.3 * max(south, 0.0));
    let snowy = smoothstep(frame.air.y - 100.0, frame.air.y + 100.0, z);
    return vec3<f32>(t_c, water, snowy);
}

// The stand the climate would keep on cell c: a species drawn in proportion to how well
// each suits it, present as often as it suits, of an age drawn at random.
fn climax_stand(c: vec2<i32>, z: f32, slope: f32, south: f32) -> Stand {
    let here = climate_here(z, slope, south);
    var fits = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var total = 0.0;
    for (var k = 0u; k < KINDS; k++) {
        fits[k] = suitability(k + 1u, here.x, here.y, slope, here.z);
        total += fits[k];
    }
    var pick = cell_hash(c, 1u) * total;
    var kind = NONE;
    var fit = 0.0;
    for (var k = 0u; k < KINDS; k++) {
        if (kind == NONE && pick < fits[k]) {
            kind = k + 1u;
            fit = fits[k];
        }
        pick -= fits[k];
    }
    if (kind == NONE || cell_hash(c, 2u) > fit) { return Stand(NONE, 0.0, 0.0, 0.0); }
    let h = species(kind).tallest * (0.3 + 0.6 * cell_hash(c, 3u));
    return Stand(kind, h, fit, crown_cover(kind, h, frame.forest.y));
}

fn stand(c: vec2<i32>, z: f32, slope: f32, south: f32) -> Stand {
    let n = i32(frame.forest.x);
    if (frame.air.w > 0.0 && all(c >= vec2<i32>(0)) && all(c < vec2<i32>(n))) {
        let st = forest[u32(c.y * n + c.x)];
        let kind = u32(st.x + 0.5);
        return Stand(kind, st.y, st.z, crown_cover(kind, st.y, frame.forest.y));
    }
    return climax_stand(c, z, slope, south);
}

// Slope (rise over run) and southness of ground of unit normal n.
fn slope_of(n: vec3<f32>) -> vec2<f32> {
    let g = -n.xy / max(n.z, 0.05);
    let s = length(g);
    let south = select(0.0, dot(g, frame.forest.zw) / s * min(s / 0.3, 1.0), s > 1e-4);
    return vec2<f32>(s, south);
}

// The canopy's colour: the species', varied from stand to stand, browning as it weakens.
fn crown_color(st: Stand, c: vec2<i32>) -> vec3<f32> {
    let green = species(st.kind).color * (0.75 + 0.5 * cell_hash(c, 4u));
    return mix(vec3<f32>(0.10, 0.07, 0.035), green, smoothstep(0.1, 0.5, st.vigour));
}

// The canopy over ground point p of altitude z and normal n: its colour (rgb) and the share
// of the ground it covers (a), bilinear between the four nearest cells.
fn canopy(p: vec2<f32>, z: f32, n: vec3<f32>) -> vec4<f32> {
    let q = p / frame.forest.y - 0.5;
    let c0 = vec2<i32>(floor(q));
    let f = q - floor(q);
    let ss = slope_of(n);
    var color = vec3<f32>(0.0);
    var cover = 0.0;
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let c = c0 + vec2<i32>(i, j);
            let w = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
            let st = stand(c, z, ss.x, ss.y);
            if (st.kind != NONE) {
                color += w * st.cover * crown_color(st, c);
                cover += w * st.cover;
            }
        }
    }
    return vec4<f32>(color / max(cover, 1e-6), cover);
}
