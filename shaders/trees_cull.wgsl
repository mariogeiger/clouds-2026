// trees_cull.wgsl: which trees to draw this frame, and where: the stands of the cells within
// REACH of the eye (canopy.wgsl, live in the box and the climate's beyond), STAND trees each,
// scattered in their cell, kept when in view, appended to the list trees.wgsl draws.

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var density: texture_3d<f32>;
@group(0) @binding(2) var linear: sampler;
@group(0) @binding(3) var heights: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> forest: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> trees: array<Tree>;
@group(0) @binding(6) var<storage, read_write> draw: array<atomic<u32>, 4>;

const REACH: f32 = 5000.0;     // distance up to which trees are drawn (m)
const SCRUB_REACH: f32 = 1500.0;

// The square of cells, CULL a side, centred on the eye's cell.
const CULL: u32 = 667u;

@compute @workgroup_size(8, 8)
fn cull_trees(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= vec2<u32>(CULL))) { return; }
    let cell = frame.forest.y;
    let c = vec2<i32>(floor(frame.eye.xy / cell)) + vec2<i32>(id.xy) - i32(CULL / 2u);
    let centre = (vec2<f32>(c) + 0.5) * cell;
    // Within the near heightmap, short of the band where the terrain drawn morphs away from it.
    if (!in_near(centre, MORPH + cell)) { return; }
    let z = terrain_height(centre);
    let gx = (terrain_height(centre + vec2<f32>(0.5 * cell, 0.0)) - terrain_height(centre - vec2<f32>(0.5 * cell, 0.0))) / cell;
    let gy = (terrain_height(centre + vec2<f32>(0.0, 0.5 * cell)) - terrain_height(centre - vec2<f32>(0.0, 0.5 * cell))) / cell;
    let st = stand(c, z, length(vec2<f32>(gx, gy)), slope_of(normalize(vec3<f32>(-gx, -gy, 1.0))).y);
    if (st.kind == NONE || st.height < 0.3) { return; }
    let reach = select(REACH, SCRUB_REACH, st.kind == SCRUB);
    let color = crown_color(st, c);
    for (var t = 0u; t < STAND; t++) {
        let jitter = vec2<f32>(cell_hash(c, 10u + t), cell_hash(c, 20u + t)) - 0.5;
        let xy = centre + jitter * 0.8 * cell;
        let h = st.height * (0.75 + 0.5 * cell_hash(c, 30u + t));
        let base = vec3<f32>(xy, terrain_height(xy) - 0.3);
        let middle = base + vec3<f32>(0.0, 0.0, 0.5 * h);
        if (distance(middle, frame.eye.xyz) > reach) { continue; }
        let clip = frame.view_proj * vec4<f32>(middle, 1.0);
        let r = max(0.6 * h, species(st.kind).crown * h);
        // In view: in front of the eye and within the frustum, widened by the tree's size.
        let margin = r * 2.5 / max(clip.w, 1.0);
        if (clip.w <= 0.0 || any(abs(clip.xy / clip.w) > vec2<f32>(1.0 + margin))) { continue; }
        let slot = atomicAdd(&draw[1], 1u);
        if (slot >= arrayLength(&trees)) { return; }
        trees[slot] = Tree(vec4<f32>(base, h), vec4<f32>(color, f32(st.kind) + 0.5 * cell_hash(c, 40u + t)));
    }
}
