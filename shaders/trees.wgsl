// trees.wgsl: the trees trees_cull.wgsl listed, each a crown of two cones of eight sides, one
// squat cone for scrub, built from the vertex index alone; lit by the sun through the clouds
// and by the sky, darker toward the foot of the crown, which its own needles shade.

@group(1) @binding(0) var<storage, read> trees: array<Tree>;

struct TreeOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) color: vec3<f32>,
    @location(3) up: f32,
}

const SIDES: u32 = 8u;
const TREE_VERTICES: u32 = 2u * 3u * SIDES;

@vertex
fn tree_vertex(@builtin(vertex_index) vi: u32, @builtin(instance_index) ti: u32) -> TreeOut {
    var out: TreeOut;
    // The cull may have counted more trees than its list holds.
    if (ti >= arrayLength(&trees)) { return out; }
    let tree = trees[ti];
    let h = tree.place.w;
    let kind = u32(tree.look.w);
    let turn = fract(tree.look.w) * 2.0 * 6.2831853 / f32(SIDES);
    let r = species(kind).crown * h;
    let tier = vi / (3u * SIDES);
    let side = (vi / 3u) % SIDES;
    let corner = vi % 3u;
    // Heights (over h) of each cone's rim and apex, and its radius.
    var bottom = 0.12;
    var top = 0.8;
    var radius = r;
    if (tier == 1u) {
        bottom = 0.45;
        top = 1.0;
        radius = 0.65 * r;
    }
    if (kind == SCRUB) {
        bottom = 0.0;
        top = select(1.0, 0.0, tier == 1u);
        radius = select(r, 0.0, tier == 1u);
    }
    let rise = (top - bottom) * h;
    var a = (f32(side) + 0.5) / f32(SIDES) * 6.2831853 + turn;
    var offset = vec3<f32>(0.0, 0.0, top * h);
    if (corner != 0u) {
        a = (f32(side) + f32(corner - 1u)) / f32(SIDES) * 6.2831853 + turn;
        offset = vec3<f32>(radius * cos(a), radius * sin(a), bottom * h);
    }
    let world = tree.place.xyz + offset;
    out.clip = frame.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.normal = vec3<f32>(rise * cos(a), rise * sin(a), radius);
    out.color = tree.look.rgb;
    out.up = offset.z / max(h, 0.01);
    return out;
}

@fragment
fn tree_fragment(in: TreeOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let p = in.world;
    let sun = frame.sun.xyz;
    // Needles let light through: a wrapped Lambert.
    let wrap = max(0.6 * dot(n, sun) + 0.4, 0.0);
    var lv = vec3<f32>(0.0, 0.0, 1.0);
    let uvw = box_uvw(p);
    if (all(uvw >= vec3<f32>(0.0)) && all(uvw <= vec3<f32>(1.0))) {
        lv = textureSampleLevel(sunlight, linear, uvw, 0.0).rgb;
    }
    let shade = 0.35 + 0.65 * in.up;
    let irradiance = light.sun.rgb * wrap * exp(-lv.x) * lv.z * shade + diffuse(lv.y, n.z) * shade;
    let radiance = in.color / PI * irradiance;
    let to_eye = frame.eye.xyz - p;
    let dist = length(to_eye);
    let haze = aerial(-to_eye / dist, dist, light.horizon.rgb);
    return vec4<f32>(radiance * haze[0] + haze[1], 1.0);
}
