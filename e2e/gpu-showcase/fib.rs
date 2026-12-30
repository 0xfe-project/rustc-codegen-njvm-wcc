#![no_std]

njvm_gpu::gpu_panic_handler!();

use njvm_gpu::global_invocation_id_x;

#[inline(never)]
fn fib(n: i32) -> i32 {
    if n <= 1 {
        n
    } else {
        fib(n - 1) + fib(n - 2)
    }
}

njvm_gpu::gpu_kernel! {
    workgroup_size = [16, 1, 1],
    pub fn fib_kernel(out: *mut i32, n: u32) {
        let gid = global_invocation_id_x();
        if gid >= n {
            return;
        }
        unsafe {
            *out.add(gid as usize) = fib(gid as i32);
        }
    }
}
