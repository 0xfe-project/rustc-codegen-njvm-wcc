// Hand-written native MSL 3.x baseline: 16x16 threadgroup-tiled f32 GEMM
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

kernel void gemm_tiled(
    constant NjvmParams& p [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float tileA[256];
    threadgroup float tileB[256];
    device const float* __restrict A = reinterpret_cast<device const float*>(p.a_ptr);
    device const float* __restrict B = reinterpret_cast<device const float*>(p.b_ptr);
    device float* __restrict C = reinterpret_cast<device float*>(p.c_ptr);
    uint lx = lid.x;
    uint ly = lid.y;
    uint col = gid.x;
    uint row = gid.y;
    uint n = p.n;
    uint tiles = n / 16u;
    float sum = 0.0f;
    for (uint t = 0; t < tiles; t++) {
        uint k_base = t * 16u;
        tileA[ly * 16u + lx] = (row < n && (k_base + lx) < n) ? A[row * n + k_base + lx] : 0.0f;
        tileB[ly * 16u + lx] = ((k_base + ly) < n && col < n) ? B[(k_base + ly) * n + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16u; k++) {
            sum += tileA[ly * 16u + k] * tileB[k * 16u + lx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}
