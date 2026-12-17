// sky.wgsl: the sky of the moment, its light on the scene, and its drawing.
//
// sky_table fills the sky-view table: single scattering by air and haze, ray marched from the
// eye's altitude through Hillaire's atmosphere, the sun's light reaching each point through
// the atmosphere above it, and the ground where the ray meets it. sky_light sums the same
// scattering over the sky seen from the scene's altitude, whatever the eye's, into the sky's
// irradiance, and gives the sun's. The drawing pass shows the table behind everything, and the
// sun's disk.

const TABLE: vec2<u32> = vec2<u32>(256u, 128u);

fn single_scattering(dir: vec3<f32>, h: f32) -> vec3<f32> {
    let sun = frame.sun.xyz;
    let r = EARTH + max(h, 1.0);
    let mu = dir.z;
    var len = sphere_exit(r, mu, TOP);
    if (hits_ground(r, mu)) { len = -r * mu - sqrt(max(r * r * (mu * mu - 1.0) + EARTH * EARTH, 0.0)); }
    let c = dot(dir, sun);
    let pr = rayleigh_phase(c);
    let pm = mie_phase(c, 0.8);
    var radiance = vec3<f32>(0.0);
    var through = vec3<f32>(1.0);
    let n = 32;
    for (var i = 0; i < n; i++) {
        // Samples crowd toward the eye, where the air is densest.
        let t0 = len * pow(f32(i) / f32(n), 2.0);
        let t1 = len * pow(f32(i + 1) / f32(n), 2.0);
        let t = 0.5 * (t0 + t1);
        let dt = t1 - t0;
        let pos = vec3<f32>(0.0, 0.0, r) + dir * t;
        let ri = length(pos);
        let m = media(ri - EARTH);
        let sun_t = transmittance_to_space(ri - EARTH, dot(pos / ri, sun));
        let scatter = m.scatter_r * pr + vec3<f32>(m.scatter_m * pm);
        // Multiple scattering, roughly: a quarter of the single scattering again, isotropic.
        let multiple = (m.scatter_r + vec3<f32>(m.scatter_m)) * 0.25 / (4.0 * PI) * transmittance_to_space(ri - EARTH, 1.0) * max(sun.z + 0.1, 0.0);
        let step = exp(-m.extinction * dt);
        let source = SUN_IRRADIANCE * (scatter * sun_t + multiple);
        radiance += through * source * (1.0 - step) / max(m.extinction, vec3<f32>(1e-12));
        through *= step;
    }
    if (hits_ground(r, mu)) {
        // The land beyond the heightmaps: Lambertian, of albedo 0.12, lit by the sun through
        // the atmosphere and by a sky of about a tenth of the sun's light.
        let up = normalize(vec3<f32>(0.0, 0.0, r) + dir * len);
        let mu_s = dot(up, sun);
        let lit = transmittance_to_space(0.0, mu_s) * max(mu_s, 0.0) + vec3<f32>(0.1 * max(mu_s + 0.1, 0.0));
        radiance += through * 0.12 / PI * SUN_IRRADIANCE * lit;
    }
    return radiance;
}
