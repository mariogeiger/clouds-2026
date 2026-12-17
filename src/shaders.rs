//! shaders: the WGSL programs, each assembled from the files of shaders/ in order.
//!
//! WGSL has no includes, so a program is its parts concatenated; sample.wgsl is a template
//! instantiated once per field it samples. Every program is listed in [`all`], which the tests
//! parse and validate.

const COMMON: &str = include_str!("../shaders/common.wgsl");
const THERMO: &str = include_str!("../shaders/thermo.wgsl");

fn sampler(name: &str, buf: &str, ty: &str, dims: &str) -> String {
    include_str!("../shaders/sample.wgsl").replace("NAME", name).replace("BUF", buf).replace("TYPE", ty).replace("DIMS", dims)
}

fn advect(tail: &str) -> String {
    [
        COMMON.to_string(),
        THERMO.to_string(),
        sampler("u", "u", "f32", "vec3<u32>(grid.n.x + 1u, grid.n.y, grid.n.z)"),
        sampler("v", "v", "f32", "vec3<u32>(grid.n.x, grid.n.y + 1u, grid.n.z)"),
        sampler("w", "w", "f32", "vec3<u32>(grid.n.x, grid.n.y, grid.n.z + 1u)"),
        sampler("air", "air", "vec4<f32>", "grid.n"),
        include_str!("../shaders/advect.wgsl").to_string(),
        tail.to_string(),
    ]
    .concat()
}

pub fn advect_air() -> String {
    advect(&[CODING, include_str!("../shaders/microphysics.wgsl"), include_str!("../shaders/advect_air.wgsl")].concat())
}

pub fn advect_wind() -> String {
    advect(include_str!("../shaders/advect_wind.wgsl"))
}

const CODING: &str = include_str!("../shaders/coding.wgsl");

pub fn project() -> String {
    [COMMON, CHECKERED, include_str!("../shaders/project.wgsl")].concat()
}

/// The pressure kernels of the finest level (`fine`) or of a coarser one.
pub fn pressure(fine: bool) -> String {
    let p = include_str!("../shaders/pressure.wgsl");
    if fine { [COMMON, include_str!("../shaders/pressure_fine.wgsl"), CHECKERED, p].concat() } else { [include_str!("../shaders/pressure_coarse.wgsl"), CHECKERED, p].concat() }
}

const CHECKERED: &str = include_str!("../shaders/checkered.wgsl");

pub fn coarsen(fine: bool) -> String {
    [pressure(fine).as_str(), include_str!("../shaders/coarsen.wgsl")].concat()
}

const SPECIES: &str = include_str!("../shaders/species.wgsl");

pub fn ecology() -> String {
    [COMMON, SPECIES, include_str!("../shaders/ecology.wgsl")].concat()
}

const FRAME: &str = include_str!("../shaders/frame.wgsl");
const SCENE: &str = include_str!("../shaders/scene.wgsl");
const LOOKUPS: &str = include_str!("../shaders/lookups.wgsl");

/// A drawing pass: the frame, the scene's bindings and lookups, then `tail`.
fn drawing(tail: &str) -> String {
    [FRAME, CODING, SPECIES, SCENE, LOOKUPS, tail].concat()
}

pub fn sky_compute() -> String {
    [FRAME, include_str!("../shaders/sky.wgsl"), include_str!("../shaders/sky_compute.wgsl")].concat()
}

pub fn sky_draw() -> String {
    drawing(include_str!("../shaders/sky_draw.wgsl"))
}

pub fn light() -> String {
    [FRAME, CODING, LOOKUPS, include_str!("../shaders/light.wgsl")].concat()
}

const CANOPY: &str = include_str!("../shaders/canopy.wgsl");

pub fn terrain() -> String {
    drawing(&[CANOPY, include_str!("../shaders/terrain.wgsl")].concat())
}

pub fn trees() -> String {
    drawing(&[CANOPY, include_str!("../shaders/trees.wgsl")].concat())
}

pub fn trees_cull() -> String {
    [FRAME, CODING, SPECIES, LOOKUPS, CANOPY, include_str!("../shaders/trees_cull.wgsl")].concat()
}

pub fn clouds() -> String {
    drawing(include_str!("../shaders/clouds.wgsl"))
}

pub fn noise() -> String {
    include_str!("../shaders/noise.wgsl").to_string()
}

pub fn tonemap() -> String {
    [FRAME, include_str!("../shaders/tonemap.wgsl")].concat()
}

pub fn all() -> Vec<(&'static str, String)> {
    vec![
        ("advect_air", advect_air()),
        ("advect_wind", advect_wind()),
        ("project", project()),
        ("ecology", ecology()),
        ("pressure fine", pressure(true)),
        ("pressure coarse", pressure(false)),
        ("coarsen fine", coarsen(true)),
        ("coarsen coarse", coarsen(false)),
        ("sky compute", sky_compute()),
        ("sky draw", sky_draw()),
        ("light", light()),
        ("terrain", terrain()),
        ("clouds", clouds()),
        ("trees", trees()),
        ("trees cull", trees_cull()),
        ("noise", noise()),
        ("tonemap", tonemap()),
    ]
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_program_validates() {
        let mut failures = Vec::new();
        for (name, source) in super::all() {
            match naga::front::wgsl::parse_str(&source) {
                Err(e) => failures.push(format!("{name}: {}", e.emit_to_string(&source))),
                Ok(module) => {
                    let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
                    if let Err(e) = v.validate(&module) {
                        failures.push(format!("{name}: {}", e.emit_to_string(&source)));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }
}
