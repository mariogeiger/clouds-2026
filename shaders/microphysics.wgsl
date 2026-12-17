// microphysics.wgsl: clouds condense, precipitate, and precipitation evaporates or lands.
//
// After transport, each cell's cloud is found by saturation adjustment; cloud turns into
// precipitation by Kessler's (1969) autoconversion and collection, and precipitation in
// subsaturated air evaporates at the rate of Klemp & Wilhelmson (1978), its latent heat taken
// from the air. In the lowest air of each column the sun's warming of the ground enters as a
// heat flux, sensible over bare ground, latent in part where the forest transpires, and the
// precipitation leaving through the ground is tallied, rain apart from snow. Rock cells copy
// the air carried to the cell above them, so interpolation near the ground sees air.
// Each cell also writes what the renderer draws: saturation excess, precipitation and
// temperature, coded in an rgba8unorm 3D texture as coding.wgsl says. advect_air.wgsl calls
// these on the air it has just carried.

@group(0) @binding(10) var<storage, read_write> ground: array<vec4<f32>>;
@group(0) @binding(11) var density: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(12) var<storage, read> cover: array<f32>;

// What the air `moved` into the air cell `id` becomes over the step.
fn microphysics(id: vec3<u32>, moved: vec4<f32>) -> vec4<f32> {
    let floor = floor_at(id.x, id.y);
    let l = layers[id.z];
    var thl = moved.x;
    var qt = max(moved.y, 0.0);
    var qr = max(moved.z, 0.0);
    let m = adjust(thl, qt, l.exner, l.p);
    let heat = latent_heat(m.t) / (CP * l.exner);  // θl change per unit of water condensed

    // Cloud to precipitation: autoconversion above 1 g/kg, and collection by what falls.
    let grow = min((1e-3 * max(m.qc - 1e-3, 0.0) + 2.2 * m.qc * pow(qr, 0.875)) * grid.dt, m.qc);

    // Evaporation of precipitation, at most to saturation (cooling lowers the saturation too).
    var evap = 0.0;
    if (qr > 0.0 && m.qv < m.qs) {
        let rho = l.rho * 1e-3;  // g/cm³, the units of the formula
        let rq = rho * qr;
        let vent = 1.6 + 124.9 * pow(rq, 0.2046);
        let rate = (1.0 - m.qv / m.qs) * vent * pow(rq, 0.525)
            / (rho * (5.4e5 + 2.55e6 / (l.p * 0.01 * m.qs)));
        let l_ = latent_heat(m.t);
        let room = (m.qs - m.qv) / (1.0 + l_ * l_ * m.qs / (CP * RV * m.t * m.t));
        evap = min(min(rate * grid.dt, qr), room);
    }
    qt += evap - grow;
    qr += grow - evap;
    thl += heat * (grow - evap);

    if (id.z == floor) {
        let col = id.y * grid.n.x + id.x;
        // The sun's heat at the ground, spread over the cell: sensible, dθ = H dt / (ρ cp d Π),
        // and, where crowns cover a share f of the ground, part latent: trees transpire,
        // dqt = E dt / (ρ d), the air gaining their water vapour as the ground's heat leaves it.
        let sun = max(grid.sun.z, 0.0);
        let f = cover[col];
        let sensible = grid.heat * sun * (1.0 - 0.4 * f);
        let latent = grid.heat * sun * 0.8 * f;
        thl += sensible * grid.dt / (l.rho * CP * grid.d * l.exner);
        qt += latent / LV * grid.dt / (l.rho * grid.d);
        // Precipitation through the ground this step (kg/m², i.e. mm of water).
        let fallen = l.rho * qr * fall_speed(qr, l.rho, layers[0].rho, m.t) * grid.dt;
        let r = rain_fraction(m.t);
        var g = ground[col];
        g.x += r * fallen;
        g.y += (1.0 - r) * fallen;
        g.z = fallen / grid.dt * 3600.0;  // mm/h
        g.w = m.t;
        ground[col] = g;
    }
    textureStore(density, id, vec4<f32>(code_excess(qt - m.qs), sqrt(qr / QR_MAX), code_temperature(m.t), 1.0));
    return vec4<f32>(thl, qt, qr, m.t);
}

// What the rock cell `id` holds: the air `above` carried into the lowest air cell over it,
// without precipitation.
fn rock(id: vec3<u32>, above: vec4<f32>) -> vec4<f32> {
    textureStore(density, id, vec4<f32>(code_excess(-QC_MAX), 0.0, code_temperature(above.w), 1.0));
    return vec4<f32>(above.x, above.y, 0.0, above.w);
}
