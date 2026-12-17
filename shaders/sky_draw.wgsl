// sky_draw.wgsl: the sky behind everything, from the table, and the sun's disk.

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn sky_vertex(@builtin(vertex_index) i: u32) -> Out {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return Out(vec4<f32>(xy, 0.0, 1.0), xy);
}

fn view_ray(ndc: vec2<f32>) -> vec3<f32> {
    let far = frame.inv_view_proj * vec4<f32>(ndc, 0.0001, 1.0);
    return normalize(far.xyz / far.w - frame.eye.xyz);
}

@fragment
fn sky_fragment(in: Out) -> @location(0) vec4<f32> {
    let dir = view_ray(in.ndc);
    var color = sky_radiance(dir);
    // The sun's disk, 0.53° across, its irradiance spread over it.
    let c = dot(dir, frame.sun.xyz);
    let radius = 0.00465;
    if (c > cos(radius)) {
        color += light.sun.rgb / (PI * radius * radius) * smoothstep(cos(radius), cos(0.6 * radius), c);
    }
    return vec4<f32>(color, 1.0);
}
