use njvm_gpu::prelude::*;

#[gpu_kernel(workgroup = [64, 1, 1])]
pub fn saxpy_f32(a: f32, x: Buffer<f32>, y: Buffer<f32>, mut out: BufferMut<f32>) {
    let gid = gpu::global_id().x as usize;
    if let (Some(xv), Some(yv)) = (x.get(gid), y.get(gid)) {
        out.set(gid, a * xv + yv);
    }
}

fn main() {
    let n: usize = 256;
    let a: f32 = 2.5;
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
    let y: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.5).collect();
    let expected: Vec<f32> = x
        .iter()
        .zip(y.iter())
        .map(|(&xv, &yv)| a * xv + yv)
        .collect();

    // 1) Automatic H2D / D2H via &[f32] and &mut [f32]
    let mut out_slice = vec![0.0f32; n];
    saxpy_f32::dispatch(
        [(n as u32 + 63) / 64, 1, 1],
        a,
        x.as_slice(),
        y.as_slice(),
        out_slice.as_mut_slice(),
    )
    .expect("slice dispatch failed");

    let mut max_err_slice: f32 = 0.0;
    for i in 0..n {
        let err = (out_slice[i] - expected[i]).abs();
        if err > max_err_slice {
            max_err_slice = err;
        }
    }

    // 2) Explicit device-resident GpuBuf<f32>
    let bx = GpuBuf::from_slice(&x).expect("GpuBuf::from_slice(x) failed");
    let by = GpuBuf::from_slice(&y).expect("GpuBuf::from_slice(y) failed");
    let bout = GpuBuf::<f32>::alloc_uninit(n).expect("GpuBuf::alloc_uninit failed");
    saxpy_f32::dispatch([(n as u32 + 63) / 64, 1, 1], a, &bx, &by, &bout)
        .expect("GpuBuf dispatch failed");
    let out_buf = bout.to_vec().expect("GpuBuf::to_vec failed");

    let mut max_err_buf: f32 = 0.0;
    for i in 0..n {
        let err = (out_buf[i] - expected[i]).abs();
        if err > max_err_buf {
            max_err_buf = err;
        }
    }

    println!(
        "GPU_SINGLE_FILE_E2E_OK slice_max_err={} buf_max_err={} sample0={} sample255={}",
        max_err_slice,
        max_err_buf,
        out_slice[0],
        out_buf[n - 1]
    );
    assert_eq!(max_err_slice, 0.0, "slice dispatch numerical error != 0");
    assert_eq!(max_err_buf, 0.0, "GpuBuf dispatch numerical error != 0");
}
