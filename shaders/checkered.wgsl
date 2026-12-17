// checkered.wgsl: the layout of the pressure ψ and of its source, on every level of the
// multigrid. The cells are stored colour by colour, those of (i + j + k) even first, each
// colour row by row, so that a red-black sweep reads one colour and writes the other, each
// contiguous. A colour holds (n.x + 1) / 2 cells of every row, the last unused when n.x is odd.

fn checkered(i: u32, j: u32, k: u32, n: vec3<u32>) -> u32 {
    let h = (n.x + 1u) / 2u;
    return ((i + j + k) & 1u) * (h * n.y * n.z) + (k * n.y + j) * h + i / 2u;
}
