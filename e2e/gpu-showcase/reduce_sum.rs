#![no_std]

njvm_gpu::gpu_panic_handler!();

use njvm_gpu::{global_invocation_id_x, local_invocation_id_x, workgroup_barrier, workgroup_id_x};

njvm_gpu::shared_memory! {
    static SDATA: [i32; 64];
}

njvm_gpu::gpu_kernel! {
    workgroup_size = [64, 1, 1],
    pub fn reduce_sum(inp: *const i32, out: *mut i32, n: u32) {
        let gid = global_invocation_id_x();
        let lid = local_invocation_id_x() as usize;
        let wid = workgroup_id_x() as usize;

        let val = if gid < n {
            unsafe { *inp.add(gid as usize) }
        } else {
            0
        };
        unsafe { SDATA.write(lid, val); }
        workgroup_barrier();

        let mut stride: usize = 32;
        while stride > 0 {
            if lid < stride {
                unsafe {
                    let cur = SDATA.read(lid);
                    let other = SDATA.read(lid + stride);
                    SDATA.write(lid, cur + other);
                }
            }
            workgroup_barrier();
            stride >>= 1;
        }

        if lid == 0 {
            unsafe { *out.add(wid) = SDATA.read(0); }
        }
    }
}
