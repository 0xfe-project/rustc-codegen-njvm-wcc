#![no_std]

use njvm_gpu::prelude::*;

gpu_panic_handler!();

trait GpuSaxpy: Copy {
    fn saxpy(self, a: Self, y: Self) -> Self;
}

impl GpuSaxpy for f32 {
    #[inline(always)]
    fn saxpy(self, a: f32, y: f32) -> f32 {
        a * self + y
    }
}

#[inline(never)]
fn compute_elem<T: GpuSaxpy>(a: T, x: Buffer<T>, y: Buffer<T>, mut out: BufferMut<T>, i: usize) {
    if let (Some(xv), Some(yv)) = (x.get(i), y.get(i)) {
        out.set(i, xv.saxpy(a, yv));
    }
}

#[gpu_kernel(workgroup = [64, 1, 1])]
pub fn saxpy_f32(a: f32, x: Buffer<f32>, y: Buffer<f32>, mut out: BufferMut<f32>) {
    let gid = gpu::global_id().x as usize;
    compute_elem(a, x, y, out, gid);
}
