//! thermo: the moist thermodynamics of clouds, in f64 for the reference state.
//!
//! The same formulas run on the GPU in shaders/thermo.wgsl; the two must agree. Saturation is
//! over liquid water above 0 °C, over ice below −20 °C, and a linear blend of the two between,
//! the mixed phase of real clouds; the latent heat blends the same way.

pub const G: f64 = 9.80665;
pub const RD: f64 = 287.04;
pub const RV: f64 = 461.5;
pub const CP: f64 = 1004.6;
pub const EPS: f64 = RD / RV;
pub const KAPPA: f64 = RD / CP;
pub const P00: f64 = 100000.0;
pub const LV: f64 = 2.501e6;
pub const LS: f64 = 2.834e6;
pub const T0C: f64 = 273.15;

/// Fraction of condensate that is liquid at temperature t (K).
pub fn liquid_fraction(t: f64) -> f64 {
    ((t - (T0C - 20.0)) / 20.0).clamp(0.0, 1.0)
}

/// Saturation vapour pressure (Pa): Bolton (1980) over water, Magnus over ice, blended.
pub fn saturation_vapour_pressure(t: f64) -> f64 {
    let a = liquid_fraction(t);
    let ew = 611.2 * (17.67 * (t - T0C) / (t - 29.65)).exp();
    let ei = 611.2 * (22.46 * (t - T0C) / (t - 0.53)).exp();
    a * ew + (1.0 - a) * ei
}

pub fn saturation_mixing_ratio(t: f64, p: f64) -> f64 {
    let e = saturation_vapour_pressure(t).min(0.5 * p);
    EPS * e / (p - e)
}
