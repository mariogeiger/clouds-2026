// noise.wgsl: the clouds' sub-grid texture, made once: a field of billows that tiles space,
// each octave the complement of Worley's distance to the nearest of one random point per cell
// of a lattice that wraps around the tile. clouds.wgsl adds it to the saturation the grid
// resolves, as the fluctuations it cannot.
//
// r: octaves of 4, 8 and 16 cells across the tile; g: of 16 and 32.

@group(0) @binding(0) var out: texture_storage_3d<rgba8unorm, write>;

fn hash3(c: vec3<u32>) -> vec3<f32> {
    var h = c * vec3<u32>(1597334673u, 3812015801u, 2798796415u);
    h = (h.x ^ h.y ^ h.z) * vec3<u32>(1597334673u, 3812015801u, 2798796415u);
    h ^= h >> vec3<u32>(16u);
    h *= vec3<u32>(2246822519u);
    h ^= h >> vec3<u32>(13u);
    return vec3<f32>(h) / 4294967296.0;
}

fn billow(p: vec3<f32>, cells: u32) -> f32 {
    let q = p * f32(cells);
    let c = vec3<i32>(floor(q));
    let m = i32(cells);
    var nearest = 9.0;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let k = c + vec3<i32>(dx, dy, dz);
                let wrapped = vec3<u32>((k % m + m) % m);
                let f = vec3<f32>(k) + hash3(wrapped + vec3<u32>(cells * 7919u));
                nearest = min(nearest, dot(q - f, q - f));
            }
        }
    }
    return 1.0 - clamp(sqrt(nearest), 0.0, 1.0);
}

@compute @workgroup_size(4, 4, 4)
fn billows(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = textureDimensions(out);
    if (any(id >= n)) { return; }
    let p = (vec3<f32>(id) + 0.5) / vec3<f32>(n);
    let low = 0.5 * billow(p, 4u) + 0.3 * billow(p, 8u) + 0.2 * billow(p, 16u);
    let high = 0.6 * billow(p, 16u) + 0.4 * billow(p, 32u);
    textureStore(out, id, vec4<f32>(low, high, 0.0, 1.0));
}
