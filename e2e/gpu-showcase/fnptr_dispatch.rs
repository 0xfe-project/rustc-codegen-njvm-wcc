#![no_std]

njvm_gpu::gpu_panic_handler!();

use njvm_gpu::global_invocation_id_x;

#[inline(never)]
fn op_even(x: i32) -> i32 {
    x + 11
}

#[inline(never)]
fn op_odd(x: i32) -> i32 {
    x * 2 + 5
}

njvm_gpu::gpu_kernel! {
    workgroup_size = [32, 1, 1],
    pub fn fnptr_dispatch(inp: *const i32, out: *mut i32, n: u32) {
        let gid = global_invocation_id_x();
        if gid >= n {
            return;
        }
        let f: fn(i32) -> i32 = if (gid & 1) == 0 {
            op_even
        } else {
            op_odd
        };
        let mut acc = unsafe { *inp.add(gid as usize) };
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
        unsafe {
            *out.add(gid as usize) = acc;
        }
    }
}
