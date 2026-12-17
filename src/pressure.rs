//! pressure: the multigrid that solves the anelastic pressure equation each step.
//!
//! The method is told in shaders/pressure.wgsl. Here the levels are laid out, each half the
//! cells of the one above (rounding up) until a few dozen cells remain, their open areas
//! summed once from the terrain, and V-cycles recorded into a compute pass. The finest
//! level's solution is ψ itself, kept from step to step as the next one's first guess.

use crate::gpu::{Gpu, Kernel, Slot, whole};
use crate::shaders;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LevelUniform {
    n: [u32; 3],
    color: u32,
    nc: [u32; 3],
    scale: u32,
    n0: [u32; 3],
    _pad: u32,
}

struct Level {
    n: [u32; 3],
    smooth: [wgpu::BindGroup; 2],
    /// Down to the next level, and back up from it.
    restrict: Option<wgpu::BindGroup>,
    prolong: Option<wgpu::BindGroup>,
}

pub struct Multigrid {
    levels: Vec<Level>,
    /// The kernels, finest variant first.
    smooth: [Kernel; 2],
    restrict: [Kernel; 2],
    prolong: [Kernel; 2],
    residual: Kernel,
    residual_group: wgpu::BindGroup,
    /// Where [`Multigrid::residual`] writes b − Aψ of the finest level.
    pub residual_out: wgpu::Buffer,
    /// Red-black sweeps before and after the coarse correction, and on the coarsest level.
    pub pre: u32,
    pub post: u32,
    pub bottom: u32,
}

const W: [u32; 3] = [16, 4, 4];

/// The slots of a pressure kernel: `used` lists which of x, b, coarse, coarse_x (bindings 7
/// to 10), the coarse weights (11 to 13, as one) and coarse_active (14) it touches.
fn slots(fine: bool, used: [bool; 6]) -> Vec<Slot> {
    use Slot::*;
    let mut s = if fine { vec![Uniform, Uniform, Read, Uniform, Skip, Skip, Skip] } else { vec![Skip, Skip, Skip, Uniform, Read, Read, Read] };
    let kinds = [ReadWrite, Read, ReadWrite, ReadWrite];
    for (u, k) in used.iter().zip(kinds) {
        s.push(if *u { k } else { Skip });
    }
    s.extend([if used[4] { ReadWrite } else { Skip }; 3]);
    s.push(if used[5] { Read } else { Skip });
    while matches!(s.last(), Some(Skip)) {
        s.pop();
    }
    s
}

/// The words a level of `n` cells takes in the layout of shaders/checkered.wgsl.
pub fn checkered_len(n: [u32; 3]) -> usize {
    2 * n[0].div_ceil(2) as usize * n[1] as usize * n[2] as usize
}

pub fn dims_below(n: [u32; 3]) -> [u32; 3] {
    n.map(|a| a.div_ceil(2))
}

impl Multigrid {
    /// The levels below a finest grid of `n` cells whose solution is `psi` and right-hand side
    /// `rhs`; `common` are the grid uniform, the layers and the floors. Records the coarsening
    /// of the face weights into `encoder`.
    pub fn new(gpu: &Gpu, n: [u32; 3], psi: &wgpu::Buffer, rhs: &wgpu::Buffer, common: [&wgpu::Buffer; 3], encoder: &mut wgpu::CommandEncoder) -> Multigrid {
        let [fine_src, coarse_src] = [true, false].map(shaders::pressure);
        let src = |fine: bool| if fine { &fine_src } else { &coarse_src };
        let kernel = |fine: bool, entry: &str, used| Kernel::new(gpu, src(fine), entry, &slots(fine, used), W);
        let smooth = [true, false].map(|f| kernel(f, "relax", [true, true, false, false, false, false]));
        let restrict = [true, false].map(|f| kernel(f, "restrict_residual", [true, true, true, true, false, false]));
        let prolong = [true, false].map(|f| kernel(f, "add_correction", [true, false, true, false, false, true]));
        let residual = kernel(true, "residual", [true, true, true, false, false, false]);
        let mark_active = kernel(false, "mark_active", [false, false, true, false, false, false]);
        let coarsen = [true, false].map(|f| Kernel::new(gpu, &shaders::coarsen(f), "coarsen", &slots(f, [false, false, false, false, true, false]), W));

        // Dimensions, solutions, right-hand sides and face weights of every level.
        let mut dims = vec![n];
        let depth: usize = std::env::var("MG_DEPTH").ok().and_then(|d| d.parse().ok()).unwrap_or(usize::MAX);
        while dims.last().unwrap().iter().product::<u32>() > 64 && dims.len() < depth {
            dims.push(dims_below(*dims.last().unwrap()));
        }
        let faces = |n: [u32; 3]| {
            [(n[0] + 1) * n[1] * n[2], n[0] * (n[1] + 1) * n[2], n[0] * n[1] * (n[2] + 1)].map(|f| f as usize)
        };
        let xs: Vec<wgpu::Buffer> = dims
            .iter()
            .enumerate()
            .map(|(l, &d)| if l == 0 { psi.clone() } else { gpu.words("mg x", checkered_len(d)) })
            .collect();
        let bs: Vec<wgpu::Buffer> = dims
            .iter()
            .enumerate()
            .map(|(l, &d)| if l == 0 { rhs.clone() } else { gpu.words("mg b", checkered_len(d)) })
            .collect();
        let weights: Vec<Option<[wgpu::Buffer; 3]>> = dims
            .iter()
            .enumerate()
            .map(|(l, &d)| (l > 0).then(|| faces(d).map(|f| gpu.words("mg weights", f))))
            .collect();
        let actives: Vec<wgpu::Buffer> = dims.iter().map(|&d| gpu.words("mg active", checkered_len(d))).collect();
        let uniforms: Vec<[wgpu::Buffer; 2]> = dims
            .iter()
            .enumerate()
            .map(|(l, &d)| {
                let nc = dims.get(l + 1).copied().unwrap_or([1, 1, 1]);
                [0, 1].map(|color| gpu.uniform("mg level", &LevelUniform { n: d, color, nc, scale: 1 << l, n0: n, _pad: 0 }))
            })
            .collect();

        // Resources of a level's kernel, in slot order.
        let head = |l: usize, color: usize| -> Vec<wgpu::BindingResource> {
            let mut r = Vec::new();
            if l == 0 {
                r.extend(common.iter().map(|b| whole(b)));
            }
            r.push(whole(&uniforms[l][color]));
            if let Some(w) = &weights[l] {
                r.extend(w.iter().map(whole));
            }
            r
        };
        let variant = |l: usize| if l == 0 { 0 } else { 1 };
        let last = dims.len() - 1;
        let mut levels = Vec::new();
        for l in 0..=last {
            let v = variant(l);
            let smooth_groups = [0, 1].map(|c| {
                let mut r = head(l, c);
                r.extend([whole(&xs[l]), whole(&bs[l])]);
                smooth[v].bind(gpu, &r)
            });
            let (restrict_group, prolong_group) = if l < last {
                let mut r = head(l, 0);
                r.extend([whole(&xs[l]), whole(&bs[l]), whole(&bs[l + 1]), whole(&xs[l + 1])]);
                let down = restrict[v].bind(gpu, &r);
                let mut r = head(l, 0);
                r.extend([whole(&xs[l]), whole(&xs[l + 1]), whole(&actives[l + 1])]);
                let up = prolong[v].bind(gpu, &r);
                (Some(down), Some(up))
            } else {
                (None, None)
            };
            levels.push(Level {
                n: dims[l],
                smooth: smooth_groups,
                restrict: restrict_group,
                prolong: prolong_group,
            });
        }
        let residual_out = gpu.words("mg residual", checkered_len(n));
        let mut r = head(0, 0);
        r.extend([whole(psi), whole(rhs), whole(&residual_out)]);
        let residual_group = residual.bind(gpu, &r);

        // The coarse face weights, once: the terrain does not move.
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for l in 0..last {
                let v = variant(l);
                let mut r = head(l, 0);
                r.extend(weights[l + 1].as_ref().unwrap().iter().map(whole));
                let group = coarsen[v].bind(gpu, &r);
                let m = dims[l + 1];
                coarsen[v].run(&mut pass, &group, [m[0] + 1, m[1] + 1, m[2] + 1]);
            }
            for l in 1..=last {
                let mut r = head(l, 0);
                r.push(whole(&actives[l]));
                let group = mark_active.bind(gpu, &r);
                mark_active.run(&mut pass, &group, dims[l]);
            }
        }
        Multigrid { levels, smooth, restrict, prolong, residual, residual_group, residual_out, pre: 2, post: 2, bottom: 24 }
    }

    pub fn depth(&self) -> usize {
        self.levels.len()
    }

    pub fn dims(&self) -> Vec<[u32; 3]> {
        self.levels.iter().map(|l| l.n).collect()
    }

    fn sweep(&self, pass: &mut wgpu::ComputePass, l: usize, colors: [usize; 2]) {
        let level = &self.levels[l];
        let k = &self.smooth[(l > 0) as usize];
        for c in colors {
            k.run(pass, &level.smooth[c], [level.n[0].div_ceil(2), level.n[1], level.n[2]]);
        }
    }

    /// One V-cycle on A ψ = rhs.
    pub fn vcycle(&self, pass: &mut wgpu::ComputePass) {
        assert!(self.pre >= 1 && self.post >= 1, "the restriction and the prolongation lean on the smoothing around them");
        let last = self.levels.len() - 1;
        for l in 0..last {
            for _ in 0..self.pre {
                self.sweep(pass, l, [0, 1]);
            }
            let nc = self.levels[l + 1].n;
            self.restrict[(l > 0) as usize].run(pass, self.levels[l].restrict.as_ref().unwrap(), nc);
        }
        for _ in 0..self.bottom {
            self.sweep(pass, last, [0, 1]);
        }
        for l in (0..last).rev() {
            let n = self.levels[l].n;
            self.prolong[(l > 0) as usize].run(pass, self.levels[l].prolong.as_ref().unwrap(), [n[0].div_ceil(2), n[1], n[2]]);
            for _ in 0..self.post {
                self.sweep(pass, l, [1, 0]);
            }
        }
    }

    /// Writes b − Aψ of the finest level into `residual_out`.
    pub fn residual(&self, pass: &mut wgpu::ComputePass) {
        self.residual.run(pass, &self.residual_group, self.levels[0].n);
    }
}
