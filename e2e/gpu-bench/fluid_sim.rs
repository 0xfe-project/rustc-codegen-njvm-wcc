#![no_std]

use njvm_gpu::prelude::*;

gpu_panic_handler!();

/// 2D Dynamic Fluid Simulation step (16x16 workgroup).
///
/// Cell flags: 0 = fluid, 1 = solid obstacle, 2 = inflow jet.
/// Dynamic branching:
/// - Solid obstacles enforce no-slip zero velocity.
/// - Inflow jets inject prescribed velocity.
/// - Fluid cells compute 5-point stencil gradients & vorticity via loop-hoisted `Grid2D::interior`,
///   then dynamically branch on local CFL/speed into adaptive multi-substep turbulent relaxation
///   (variable iteration count) vs. laminar viscous-pressure update.
#[gpu_kernel(workgroup = [16, 16, 1])]
pub fn fluid_sim(
    u_in: Buffer<f32>,
    v_in: Buffer<f32>,
    flags: Buffer<u32>,
    mut u_out: BufferMut<f32>,
    mut v_out: BufferMut<f32>,
    width: u32,
    height: u32,
) {
    let x = gpu::global_id().x;
    let y = gpu::global_id().y;
    if x >= width || y >= height {
        return;
    }
    let idx = (y * width + x) as usize;
    let cell_flag = flags.get(idx).unwrap_or(1);

    // Dynamic branch 1: solid obstacle
    if cell_flag == 1 {
        u_out.set(idx, 0.0);
        v_out.set(idx, 0.0);
        return;
    }

    // Dynamic branch 2: inflow jet
    if cell_flag == 2 {
        u_out.set(idx, 1.25);
        v_out.set(idx, 0.0);
        return;
    }

    // Boundary cells: simple damping
    if let Some(ug) = u_in.grid_2d(width, height) {
        if let Some(vg) = v_in.grid_2d(width, height) {
            if let Some(fg) = flags.grid_2d(width, height) {
                if let Some(uc) = ug.interior(x, y) {
                    if let Some(vc) = vg.interior(x, y) {
                        if let Some(fc) = fg.interior(x, y) {
                            let u0 = uc.center();
                            let v0 = vc.center();

                            // Mask neighbor velocities against adjacent solid obstacles (no-slip reflection)
                            let ul = if fc.left() == 1 { -u0 } else { uc.left() };
                            let ur = if fc.right() == 1 { -u0 } else { uc.right() };
                            let uu = if fc.up() == 1 { -u0 } else { uc.up() };
                            let ud = if fc.down() == 1 { -u0 } else { uc.down() };

                            let vl = if fc.left() == 1 { -v0 } else { vc.left() };
                            let vr = if fc.right() == 1 { -v0 } else { vc.right() };
                            let vu = if fc.up() == 1 { -v0 } else { vc.up() };
                            let vd = if fc.down() == 1 { -v0 } else { vc.down() };

                            let lap_u = ul + ur + uu + ud - 4.0 * u0;
                            let lap_v = vl + vr + vu + vd - 4.0 * v0;
                            let div = 0.5 * ((ur - ul) + (vd - vu));
                            let curl = 0.5 * ((vr - vl) - (ud - uu));

                            let speed2 = u0 * u0 + v0 * v0;
                            let mut u_cur = u0;
                            let mut v_cur = v0;

                            // Dynamic branch 3: turbulent high-CFL adaptive sub-stepping vs. laminar step
                            if speed2 > 0.16 {
                                let substeps: u32 = if speed2 > 0.64 { 16 } else { 8 };
                                let dt = 0.015f32;
                                let mut s: u32 = 0;
                                while s < substeps {
                                    let du_dx = if u_cur >= 0.0 { u_cur - ul } else { ur - u_cur };
                                    let du_dy = if v_cur >= 0.0 { u_cur - uu } else { ud - u_cur };
                                    let dv_dx = if u_cur >= 0.0 { v_cur - vl } else { vr - v_cur };
                                    let dv_dy = if v_cur >= 0.0 { v_cur - vu } else { vd - v_cur };

                                    let eddy = 0.02 + 0.04 * (curl * curl) / (1.0 + speed2);
                                    u_cur += dt * (-(u_cur * du_dx + v_cur * du_dy) + eddy * lap_u - 0.25 * div);
                                    v_cur += dt * (-(u_cur * dv_dx + v_cur * dv_dy) + eddy * lap_v - 0.25 * div);
                                    s += 1;
                                }
                            } else {
                                // Laminar regime: single explicit diffusion + divergence damping
                                let dt = 0.04f32;
                                let du_dx = 0.5 * (ur - ul);
                                let du_dy = 0.5 * (ud - uu);
                                let dv_dx = 0.5 * (vr - vl);
                                let dv_dy = 0.5 * (vd - vu);
                                u_cur = u0 + dt * (-(u0 * du_dx + v0 * du_dy) + 0.02 * lap_u - 0.2 * div);
                                v_cur = v0 + dt * (-(u0 * dv_dx + v0 * dv_dy) + 0.02 * lap_v - 0.2 * div);
                            }

                            u_out.set(idx, u_cur);
                            v_out.set(idx, v_cur);
                            return;
                        }
                    }
                }
            }
        }
    }

    // Outer domain boundary fallback
    u_out.set(idx, u_in.get(idx).unwrap_or(0.0) * 0.95);
    v_out.set(idx, v_in.get(idx).unwrap_or(0.0) * 0.95);
}
