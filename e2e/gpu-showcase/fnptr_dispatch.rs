#![no_std]

use njvm_gpu::prelude::*;

gpu_panic_handler!();

#[inline(never)]
fn op_even(x: i32) -> i32 {
    x + 11
}

#[inline(never)]
fn op_odd(x: i32) -> i32 {
    x * 2 + 5
}

#[gpu_kernel(workgroup = [32, 1, 1])]
pub fn fnptr_dispatch(inp: Buffer<i32>, mut out: BufferMut<i32>) {
    let gid = gpu::global_id().x;
    let idx = gid as usize;
    let Some(mut acc) = inp.get(idx) else {
        return;
    };
    let f: fn(i32) -> i32 = if (gid & 1) == 0 { op_even } else { op_odd };
    let mut phase: u32 = if (gid & 1) == 0 { 1 } else { 2 };
    let mut steps: u32 = 0;
    loop {
        if phase == 1 {
            acc = f(acc);
            steps += 1;
            if steps >= 3 {
                break;
            }
            phase = 2;
        } else {
            acc = f(acc) + 1;
            steps += 1;
            if steps >= 3 {
                break;
            }
            phase = 1;
        }
    }
    out.set(idx, acc);
}
