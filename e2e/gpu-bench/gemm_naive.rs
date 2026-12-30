#![no_std]

use njvm_gpu::prelude::*;

gpu_panic_handler!();

#[gpu_kernel(workgroup = [16, 16, 1])]
pub fn gemm_naive(
    a: Buffer<f32>,
    b: Buffer<f32>,
    mut c: BufferMut<f32>,
    n: u32,
) {
    let col = gpu::global_id().x;
    let row = gpu::global_id().y;
    if row >= n || col >= n {
        return;
    }
    let row_off = row * n;
    if let Some(ac) = a.cursor(row_off, n) {
        if let Some(bc) = b.strided_cursor(col, n, n) {
            let zip = ac.zip_strided(bc);
            let mut sum = 0.0f32;
            let mut k: u32 = 0;
            while let Some((av, bv)) = zip.get(k) {
                sum += av * bv;
                k += 1;
            }
            c.set((row_off + col) as usize, sum);
        }
    }
}
