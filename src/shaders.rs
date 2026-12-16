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
    advect(include_str!("../shaders/advect_air.wgsl"))
}

pub fn advect_wind() -> String {
    advect(include_str!("../shaders/advect_wind.wgsl"))
}

pub fn microphysics() -> String {
    [COMMON, THERMO, include_str!("../shaders/microphysics.wgsl")].concat()
}

pub fn project() -> String {
    [COMMON, include_str!("../shaders/project.wgsl")].concat()
}

/// The pressure kernels of the finest level (`fine`) or of a coarser one.
pub fn pressure(fine: bool) -> String {
    let p = include_str!("../shaders/pressure.wgsl");
    if fine { [COMMON, include_str!("../shaders/pressure_fine.wgsl"), p].concat() } else { [include_str!("../shaders/pressure_coarse.wgsl"), p].concat() }
}

pub fn coarsen(fine: bool) -> String {
    [pressure(fine).as_str(), include_str!("../shaders/coarsen.wgsl")].concat()
}

pub fn all() -> Vec<(&'static str, String)> {
    vec![
        ("advect_air", advect_air()),
        ("advect_wind", advect_wind()),
        ("microphysics", microphysics()),
        ("project", project()),
        ("pressure fine", pressure(true)),
        ("pressure coarse", pressure(false)),
        ("coarsen fine", coarsen(true)),
        ("coarsen coarse", coarsen(false)),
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
