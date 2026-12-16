//! sounding: the air that flows in from upwind, and the reference state it defines.
//!
//! The upstream air is set by a few numbers: the potential temperature at sea level, the
//! stability (Brunt–Väisälä frequency) of the troposphere and of the stratosphere above the
//! tropopause, a relative humidity that falls off above the middle troposphere, and a wind that
//! grows with height. From them, in f64, this module integrates the hydrostatic reference state
//! of the anelastic equations: the Exner function Π0, pressure p0 and density ρ0 for every layer
//! of the box, and the virtual potential temperature θv0 against which buoyancy is measured.

use crate::thermo;

/// The upstream air, the knobs a visitor turns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sounding {
    /// Potential temperature at sea level (K).
    pub theta_sea: f64,
    /// Brunt–Väisälä frequency of the dry troposphere (1/s).
    pub n_troposphere: f64,
    /// Altitude of the tropopause (m).
    pub tropopause: f64,
    /// Brunt–Väisälä frequency of the stratosphere (1/s).
    pub n_stratosphere: f64,
    /// Relative humidity of the lower troposphere, 0..1, with respect to the saturation the
    /// model condenses at: over water above 0 °C, over ice below −20 °C, blended between.
    pub humidity: f64,
    /// Altitude up to which that humidity holds (m); it then falls linearly to a fifth of it at
    /// the tropopause.
    pub moist_top: f64,
    /// Wind at 2000 m (m/s), and its growth with height (1/s).
    pub wind: f64,
    pub shear: f64,
}

impl Default for Sounding {
    fn default() -> Self {
        Sounding {
            theta_sea: 291.0,
            n_troposphere: 0.0105,
            tropopause: 11000.0,
            n_stratosphere: 0.02,
            humidity: 0.88,
            moist_top: 6000.0,
            wind: 12.0,
            shear: 0.0012,
        }
    }
}

/// One layer of the reference state, as the GPU reads it (`Layer` in common.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Layer {
    /// Reference density at the centre of the layer (kg/m³).
    pub rho: f32,
    /// Reference density on the face below the layer, where w lives (kg/m³).
    pub rho_w: f32,
    /// Exner function Π0 = (p0 / p00)^(Rd/cp) at the centre.
    pub exner: f32,
    /// Reference pressure at the centre (Pa).
    pub p: f32,
    /// Reference virtual potential temperature θv0 (K).
    pub thv: f32,
    /// Reference temperature (K), which decides whether precipitation falls as rain or snow.
    pub t: f32,
    /// Inflow wind (m/s), liquid-water potential temperature (K) and total water (kg/kg).
    pub u: f32,
    pub thl: f32,
    pub qt: f32,
    /// Rate of the Rayleigh sponge under the lid (1/s).
    pub damp: f32,
    pub _pad: [f32; 2],
}

impl Sounding {
    /// Potential temperature of the dry upstream air at altitude z (m).
    pub fn theta(&self, z: f64) -> f64 {
        let g = thermo::G;
        let zt = self.tropopause;
        let below = |z: f64| self.theta_sea * (self.n_troposphere.powi(2) * z / g).exp();
        if z <= zt { below(z) } else { below(zt) * (self.n_stratosphere.powi(2) * (z - zt) / g).exp() }
    }

    pub fn relative_humidity(&self, z: f64) -> f64 {
        let (z1, z2) = (self.moist_top, self.tropopause.max(self.moist_top + 1.0));
        let h = self.humidity;
        if z <= z1 {
            h
        } else if z <= z2 {
            h * (1.0 - 0.8 * (z - z1) / (z2 - z1))
        } else {
            0.2 * h * (-(z - z2) / 2000.0).exp()
        }
    }

    pub fn wind_at(&self, z: f64) -> f64 {
        (self.wind + self.shear * (z - 2000.0)).clamp(0.3 * self.wind, 3.0 * self.wind)
    }

    /// The reference state of `nz` layers of thickness `d` above the box floor `z0`; the last
    /// entry (index nz) carries only the density of the lid face. `sponge` is the depth of the
    /// Rayleigh layer under the lid, `tau` its e-folding time at the lid.
    pub fn layers(&self, z0: f64, d: f64, nz: usize, sponge: f64, tau: f64) -> Vec<Layer> {
        // Hydrostatic balance of the moist upstream air, dΠ/dz = -g / (cp θv), integrated with
        // RK4 from sea level at 1013.25 hPa in steps of at most 10 m. θv depends on the vapour,
        // which depends on the pressure: a fixed-point inner loop settles it.
        let state = |z: f64, exner: f64| -> (f64, f64) {
            let theta = self.theta(z);
            let p = thermo::P00 * exner.powf(1.0 / thermo::KAPPA);
            let t = theta * exner;
            let qv = self.relative_humidity(z) * thermo::saturation_mixing_ratio(t, p);
            (theta * (1.0 + (1.0 / thermo::EPS - 1.0) * qv), qv)
        };
        let slope = |z: f64, exner: f64| -thermo::G / (thermo::CP * state(z, exner).0);
        let mut z = 0.0;
        let mut exner = (101325.0 / thermo::P00).powf(thermo::KAPPA);
        let mut exner_at = |target: f64| -> f64 {
            while z < target {
                let h = (target - z).min(10.0);
                let k1 = slope(z, exner);
                let k2 = slope(z + h / 2.0, exner + h / 2.0 * k1);
                let k3 = slope(z + h / 2.0, exner + h / 2.0 * k2);
                let k4 = slope(z + h, exner + h * k3);
                exner += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                z += h;
            }
            exner
        };
        let top = z0 + d * nz as f64;
        let mut out = Vec::with_capacity(nz + 1);
        for k in 0..=nz {
            let zf = z0 + d * k as f64; // the face below layer k
            let zc = zf + d / 2.0; // its centre
            let exf = exner_at(zf);
            let exc = exner_at(zc);
            let (thvf, _) = state(zf, exf);
            let (thvc, qv) = state(zc, exc);
            let pf = thermo::P00 * exf.powf(1.0 / thermo::KAPPA);
            let pc = thermo::P00 * exc.powf(1.0 / thermo::KAPPA);
            let theta = self.theta(zc);
            let s = ((zc - (top - sponge)) / sponge).clamp(0.0, 1.0);
            out.push(Layer {
                rho: (pc / (thermo::RD * exc * thvc)) as f32,
                rho_w: (pf / (thermo::RD * exf * thvf)) as f32,
                exner: exc as f32,
                p: pc as f32,
                thv: thvc as f32,
                t: (theta * exc) as f32,
                u: self.wind_at(zc) as f32,
                thl: theta as f32,
                qt: qv as f32,
                damp: ((std::f64::consts::FRAC_PI_2 * s).sin().powi(2) / tau) as f32,
                _pad: [0.0; 2],
            });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hydrostatic_and_plausible() {
        let s = Sounding::default();
        let layers = s.layers(0.0, 50.0, 300, 4000.0, 100.0);
        // Sea-level pressure, and the hydrostatic drop dp/dz = -ρ g between layers.
        assert!((layers[0].p - 101325.0 + 50.0 / 2.0 * 1.2 * 9.8).abs() < 30.0);
        for k in 1..300 {
            let dp = (layers[k].p - layers[k - 1].p) as f64;
            let rho = 0.5 * (layers[k].rho + layers[k - 1].rho) as f64;
            assert!((dp / 50.0 + rho * thermo::G).abs() < 0.01 * rho * thermo::G, "layer {k}");
        }
        // 500 hPa near 5.6 km, as in the real atmosphere.
        let k500 = layers.iter().position(|l| l.p < 50000.0).unwrap();
        assert!((5000..6200).contains(&(k500 * 50)), "500 hPa at {} m", k500 * 50);
    }
}
