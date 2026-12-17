// coding.wgsl: how the density texture codes the water and the temperature of the air, written
// by microphysics.wgsl and read by the renderer.
//
// r: the saturation excess s = qt − qs (kg/kg), the cloud water where positive, the vapour
// lacking for saturation where negative, as 0.5 + 0.5 sign(s) √(|s| / QC_MAX). Interpolating
// s and keeping its positive part, rather than interpolating the cloud water, puts a cloud's
// edge where its air saturates, within a cell. g: √(qr / QR_MAX), the precipitation.
// b: (T − 233.15 K) / 60 K, so −40 °C to +20 °C.

const QC_MAX: f32 = 3e-3;  // saturation excess coded as ±1 (kg/kg)
const QR_MAX: f32 = 3e-3;  // precipitation coded as 1 (kg/kg)
// The renderer adds fluctuations of s of up to SUBGRID times the saturation mixing ratio.
const SUBGRID: f32 = 0.25;

fn code_excess(s: f32) -> f32 { return 0.5 + 0.5 * sign(s) * sqrt(min(abs(s) / QC_MAX, 1.0)); }
fn decode_excess(r: f32) -> f32 {
    let x = 2.0 * r - 1.0;
    return sign(x) * x * x * QC_MAX;
}
fn code_temperature(t: f32) -> f32 { return clamp((t - 233.15) / 60.0, 0.0, 1.0); }
fn decode_temperature(b: f32) -> f32 { return 233.15 + 60.0 * b; }
