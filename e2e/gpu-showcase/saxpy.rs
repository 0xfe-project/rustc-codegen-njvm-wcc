#![no_std]

njvm_gpu::gpu_panic_handler!();

use njvm_gpu::global_invocation_id_x;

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
fn compute_elem<T: GpuSaxpy>(a: T, x: *const T, y: *const T, out: *mut T, i: usize) {
    unsafe {
        let xv = *x.add(i);
        let yv = *y.add(i);
        *out.add(i) = xv.saxpy(a, yv);
    }
}

njvm_gpu::gpu_kernel! {
    workgroup_size = [64, 1, 1],
    pub fn saxpy_f32(a: f32, x: *const f32, y: *const f32, out: *mut f32, n: u32) {
        let gid = global_invocation_id_x();
        if gid >= n {
            return;
        }
        compute_elem(a, x, y, out, gid as usize);
    }
}
