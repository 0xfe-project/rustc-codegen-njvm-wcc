#![no_std]

use njvm_gpu::prelude::*;

gpu_panic_handler!();

#[inline(never)]
fn fib(n: i32) -> i32 {
    if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}

#[gpu_kernel(workgroup = [16, 1, 1])]
pub fn fib_kernel(mut out: BufferMut<i32>) {
    let gid = gpu::global_id().x as usize;
    if gid < out.len() {
        out.set(gid, fib(gid as i32));
    }
}
