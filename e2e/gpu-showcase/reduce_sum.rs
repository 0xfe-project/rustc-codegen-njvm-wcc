#![no_std]

use njvm_gpu::prelude::*;

gpu_panic_handler!();

#[gpu_shared]
static SDATA: Shared<i32, 64> = Shared::new();

#[gpu_kernel(workgroup = [64, 1, 1])]
pub fn reduce_sum(inp: Buffer<i32>, mut out: BufferMut<i32>) {
    let gid = gpu::global_id().x as usize;
    let lid = gpu::local_id().x as usize;
    let wid = gpu::workgroup_id().x as usize;

    SDATA.store(lid, inp.get(gid).unwrap_or(0));
    sync::workgroup();

    let mut stride: usize = 32;
    while stride > 0 {
        if lid < stride {
            let sum = SDATA.load(lid) + SDATA.load(lid + stride);
            SDATA.store(lid, sum);
        }
        sync::workgroup();
        stride >>= 1;
    }

    if lid == 0 {
        out.set(wid, SDATA.load(0));
    }
}
