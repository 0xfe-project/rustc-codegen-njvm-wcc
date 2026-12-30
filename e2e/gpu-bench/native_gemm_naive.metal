// Hand-written native MSL 3.x baseline: naive f32 GEMM
// njvm_workgroup_size: 16 16 1
#include <metal_stdlib>
using namespace metal;

struct NjvmParams {
    uint64_t a_ptr;
    uint32_t a_len;
    uint8_t _pad0[4];
    uint64_t b_ptr;
    uint32_t b_len;
    uint8_t _pad1[4];
    uint64_t c_ptr;
    uint32_t c_len;
    uint32_t n;
};

kernel void gemm_naive(
    constant NjvmParams& p [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    uint n = p.n;
    if (row >= n || col >= n) return;
    device const float* __restrict A = reinterpret_cast<device const float*>(p.a_ptr);
    device const float* __restrict B = reinterpret_cast<device const float*>(p.b_ptr);
    device float* __restrict C = reinterpret_cast<device float*>(p.c_ptr);
    float sum = 0.0f;
    uint row_off = row * n;
    for (uint k = 0; k < n; k++) {
        sum += A[row_off + k] * B[k * n + col];
    }
    C[row_off + col] = sum;
}
