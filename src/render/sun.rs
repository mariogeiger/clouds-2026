//! sun: where the sun stands over the Matterhorn at a day of the year and an hour.
//!
//! Solar declination by Cooper's formula and the hour angle of local solar time, at the
//! summit's latitude; accurate to a fraction of a degree, which is what shadows need.

/// Unit vector toward the sun in (east, north, up) for `day` of the year (1–365) and local
/// solar time `hour` (0–24) at latitude `lat` (degrees).
pub fn direction(day: f64, hour: f64, lat: f64) -> [f64; 3] {
    let decl = (23.44f64).to_radians() * (2.0 * std::f64::consts::PI * (284.0 + day) / 365.0).sin();
    let h = (15.0 * (hour - 12.0)).to_radians();
    let phi = lat.to_radians();
    // In the frame (east, north, up): the sun's position from its hour angle and declination.
    let up = phi.sin() * decl.sin() + phi.cos() * decl.cos() * h.cos();
    let east = -decl.cos() * h.sin();
    let north = phi.cos() * decl.sin() - phi.sin() * decl.cos() * h.cos();
    [east, north, up]
}

#[cfg(test)]
mod tests {
    #[test]
    fn noon_at_the_solstice() {
        let [e, n, u] = super::direction(172.0, 12.0, 45.98);
        let elevation = u.asin().to_degrees();
        assert!((elevation - (90.0 - 45.98 + 23.44)).abs() < 0.3, "{elevation}");
        assert!(e.abs() < 1e-9 && n < 0.0, "due south at noon");
        let [e, _, _] = super::direction(172.0, 9.0, 45.98);
        assert!(e > 0.0, "east in the morning");
    }
}
