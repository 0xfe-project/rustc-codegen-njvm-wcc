// Hand-written native MSL 3.x baseline: Flash-style Tiled Scaled Dot-Product Attention
// njvm_workgroup_size: 32 8 1
#include <metal_stdlib>
using namespace metal;

struct NjvmParams {
    uint64_t q_ptr;
    uint32_t q_len;
    uint8_t _pad0[4];
    uint64_t k_ptr;
    uint32_t k_len;
    uint8_t _pad1[4];
    uint64_t v_ptr;
    uint32_t v_len;
    uint8_t _pad2[4];
    uint64_t o_ptr;
    uint32_t o_len;
    uint32_t seq_len;
    uint32_t num_heads;
};

static inline float fast_exp(float x) {
    float xc = x < -80.0f ? -80.0f : (x > 80.0f ? 80.0f : x);
    float z = xc * 1.44269504f;
    int32_t n_i = static_cast<int32_t>(z);
    int32_t n = (static_cast<float>(n_i) > z) ? (n_i - 1) : n_i;
    float f = z - static_cast<float>(n);
    float p = 1.0f + f * (0.69314718f + f * (0.24022651f + f * (0.05550411f + f * 0.00961813f)));
    float scale = as_type<float>(static_cast<uint32_t>(n + 127) << 23u);
    return p * scale;
}

kernel void attention_tiled(
    constant NjvmParams& params [[buffer(0)]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 wgid [[threadgroup_position_in_grid]]
) {
    threadgroup float sh_q[256];
    threadgroup float sh_k[256];
    threadgroup float sh_v[256];
    threadgroup float sh_s[64];

    device const float* __restrict q = reinterpret_cast<device const float*>(params.q_ptr);
    device const float* __restrict k = reinterpret_cast<device const float*>(params.k_ptr);
    device const float* __restrict v = reinterpret_cast<device const float*>(params.v_ptr);
    device float* __restrict o = reinterpret_cast<device float*>(params.o_ptr);

    uint32_t lx = lid.x;
    uint32_t ly = lid.y;
    uint32_t head = wgid.y;
    uint32_t seq_len = params.seq_len;
    if (head >= params.num_heads) {
        return;
    }

    uint32_t q_row = wgid.x * 8u + ly;
    uint32_t head_base = head * seq_len * 32u;

    sh_q[ly * 32u + lx] = (q_row < seq_len) ? q[head_base + q_row * 32u + lx] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = 0.176776695f;
    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float o_acc = 0.0f;

    uint32_t tiles = seq_len / 8u;
    for (uint32_t t = 0u; t < tiles; t++) {
        uint32_t k_row = t * 8u + ly;
        uint32_t kv_idx = head_base + k_row * 32u + lx;
        sh_k[ly * 32u + lx] = k[kv_idx];
        sh_v[ly * 32u + lx] = v[kv_idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lx < 8u) {
            float dot = 0.0f;
            for (uint32_t d = 0u; d < 32u; d++) {
                dot += sh_q[ly * 32u + d] * sh_k[lx * 32u + d];
            }
            sh_s[ly * 8u + lx] = dot * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tile_max = m_i;
        for (uint32_t j = 0u; j < 8u; j++) {
            float s = sh_s[ly * 8u + j];
            if (s > tile_max) {
                tile_max = s;
            }
        }

        float alpha = fast_exp(m_i - tile_max);
        o_acc *= alpha;
        l_i *= alpha;

        for (uint32_t j = 0u; j < 8u; j++) {
            float p = fast_exp(sh_s[ly * 8u + j] - tile_max);
            l_i += p;
            o_acc += p * sh_v[j * 32u + lx];
        }
        m_i = tile_max;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_row < seq_len) {
        o[head_base + q_row * 32u + lx] = (l_i > 0.0f) ? (o_acc / l_i) : 0.0f;
    }
}
