#![no_std]

use njvm_gpu::prelude::*;

gpu_panic_handler!();

#[gpu_shared]
static TILE_A: Shared<f32, 256> = Shared::new();

#[gpu_shared]
static TILE_B: Shared<f32, 256> = Shared::new();

#[gpu_kernel(workgroup = [16, 16, 1])]
pub fn gemm_tiled(
    a: Buffer<f32>,
    b: Buffer<f32>,
    mut c: BufferMut<f32>,
    n: u32,
) {
    let lx = gpu::local_id().x;
    let ly = gpu::local_id().y;
    let blx = Bounded::<16>::clamped(lx);
    let bly = Bounded::<16>::clamped(ly);
    let col = gpu::global_id().x;
    let row = gpu::global_id().y;

    let tiles = n / 16;
    let row_off = row * n;
    let mut sum = 0.0f32;
    let mut t: u32 = 0;

    while t < tiles {
        let k_base = t * 16;
        let av = a.get((row_off + k_base + lx) as usize).unwrap_or(0.0);
        let bv = b.get(((k_base + ly) * n + col) as usize).unwrap_or(0.0);
        TILE_A.store_2d(bly, blx, av);
        TILE_B.store_2d(bly, blx, bv);
        sync::workgroup();

        let mut k: u32 = 0;
        while let Some(bk) = Bounded::<16>::new(k) {
            sum += TILE_A.load_2d(bly, bk) * TILE_B.load_2d(bk, blx);
            k += 1;
        }
        sync::workgroup();
        t += 1;
    }

    if row < n && col < n {
        c.set((row_off + col) as usize, sum);
    }
}
