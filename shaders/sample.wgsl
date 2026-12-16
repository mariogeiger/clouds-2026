// sample.wgsl: trilinear sampling of a field stored as an mx × my × mz array, x fastest.
//
// A template: src/atmosphere.rs instantiates it once per field, replacing NAME by the
// function's suffix, BUF by the array, TYPE by its element type and DIMS by an expression of
// its dimensions. The point q is in the field's own index space (q = (i, j, k) at element
// (i, j, k)) and is clamped into the array, which extends the field flat beyond its edges.

fn sample_NAME(q: vec3<f32>) -> TYPE {
    let m = DIMS;
    let c = clamp(q, vec3<f32>(0.0), vec3<f32>(m - vec3<u32>(1u)));
    let i = min(vec3<u32>(c), m - vec3<u32>(2u));
    let f = c - vec3<f32>(i);
    let sy = m.x;
    let sz = m.x * m.y;
    let b = i.x + i.y * sy + i.z * sz;
    let c00 = mix(BUF[b], BUF[b + 1u], f.x);
    let c10 = mix(BUF[b + sy], BUF[b + sy + 1u], f.x);
    let c01 = mix(BUF[b + sz], BUF[b + sz + 1u], f.x);
    let c11 = mix(BUF[b + sz + sy], BUF[b + sz + sy + 1u], f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}
