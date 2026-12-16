// pressure_fine.wgsl: the finest level's open areas, from the terrain (common.wgsl): its
// faces are one cell wide, so a face's open area times ρ0 is its weight.

fn ax(i: u32, j: u32, k: u32) -> f32 { return coef_x(i, j, k); }
fn ay(i: u32, j: u32, k: u32) -> f32 { return coef_y(i, j, k); }
fn az(i: u32, j: u32, k: u32) -> f32 { return coef_z(i, j, k); }
fn is_active(i: u32, j: u32, k: u32) -> bool { return is_air(i, j, k); }
