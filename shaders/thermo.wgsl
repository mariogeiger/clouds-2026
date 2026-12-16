// thermo.wgsl: moist thermodynamics, as src/thermo.rs has it in f64.
//
// The air carries the liquid-water potential temperature θl = θ − L qc / (cp Π) and the total
// water qt = qv + qc, both conserved when vapour condenses or cloud evaporates; the cloud water
// qc is not carried but found again each time, by saturation adjustment. Saturation is over
// water above 0 °C, over ice below −20 °C and blended between; the latent heat blends alike.

const G: f32 = 9.80665;
const RD: f32 = 287.04;
const RV: f32 = 461.5;
const CP: f32 = 1004.6;
const EPS: f32 = 0.621981;   // RD / RV
const LV: f32 = 2.501e6;
const LS: f32 = 2.834e6;
const T0C: f32 = 273.15;

fn liquid_fraction(t: f32) -> f32 { return clamp((t - (T0C - 20.0)) / 20.0, 0.0, 1.0); }

fn latent_heat(t: f32) -> f32 {
    let a = liquid_fraction(t);
    return a * LV + (1.0 - a) * LS;
}

fn saturation_vapour_pressure(t: f32) -> f32 {
    let a = liquid_fraction(t);
    let ew = 611.2 * exp(17.67 * (t - T0C) / (t - 29.65));
    let ei = 611.2 * exp(22.46 * (t - T0C) / (t - 0.53));
    return a * ew + (1.0 - a) * ei;
}

fn saturation_mixing_ratio(t: f32, p: f32) -> f32 {
    let e = min(saturation_vapour_pressure(t), 0.5 * p);
    return EPS * e / (p - e);
}

struct Moist {
    t: f32,    // temperature (K)
    qc: f32,   // cloud condensate, liquid and ice (kg/kg)
    qv: f32,   // vapour (kg/kg)
    qs: f32,   // saturation mixing ratio at t (kg/kg)
}

// Saturation adjustment: the temperature T = Π θl + L qc / cp at which the air holds exactly
// its saturation, or none, solved by Newton's method from the liquid-water temperature.
fn adjust(thl: f32, qt: f32, exner: f32, p: f32) -> Moist {
    let tl = thl * exner;
    var qs = saturation_mixing_ratio(tl, p);
    if (qt <= qs) { return Moist(tl, 0.0, qt, qs); }
    var t = tl;
    for (var n = 0; n < 4; n++) {
        qs = saturation_mixing_ratio(t, p);
        let l = latent_heat(t);
        let f = t - tl - l / CP * (qt - qs);
        let dqs = qs * l / (RV * t * t);   // Clausius–Clapeyron
        t -= f / (1.0 + l / CP * dqs);
    }
    qs = saturation_mixing_ratio(t, p);
    let qc = max(qt - qs, 0.0);
    return Moist(t, qc, qt - qc, qs);
}

// Buoyancy (m/s²) of air (θl, qt, qr) in layer `l`: g θv' / θv0, with the virtual potential
// temperature θv = θ (1 + (1/ε − 1) qv − qc − qr) counting vapour's lightness and the load of
// cloud and precipitation.
fn buoyancy(air: vec4<f32>, l: Layer) -> f32 {
    let m = adjust(air.x, max(air.y, 0.0), l.exner, l.p);
    let thv = m.t / l.exner * (1.0 + (1.0 / EPS - 1.0) * m.qv - m.qc - max(air.z, 0.0));
    return G * (thv - l.thv) / l.thv;
}

// Share of precipitation that falls as rain rather than snow at temperature t: snow melts over
// the degree above freezing.
fn rain_fraction(t: f32) -> f32 { return clamp((t - T0C) / 1.0, 0.0, 1.0); }

// Fall speed of precipitation (m/s): rain after Klemp & Wilhelmson (1978),
// V = 36.34 (ρ qr)^0.1364 (ρ0 / ρ)^½ with ρ qr in g/cm³; snow at about 1 m/s.
fn fall_speed(qr: f32, rho: f32, rho0: f32, t: f32) -> f32 {
    let rain = 36.34 * pow(max(rho * qr * 1e-3, 1e-12), 0.1364) * sqrt(rho0 / rho);
    let snow = 1.0 * sqrt(rho0 / rho);
    let a = rain_fraction(t);
    return select(0.0, a * rain + (1.0 - a) * snow, qr > 1e-9);
}
