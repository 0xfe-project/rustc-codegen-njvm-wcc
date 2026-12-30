// Hand-written native MSL 3.x baseline: 2D Dynamic Fluid Simulation (16x16x1)
// njvm_workgroup_size: 16 16 1
#include <metal_stdlib>
using namespace metal;

struct NjvmParams {
    uint64_t u_in_ptr;
    uint32_t u_in_len;
    uint8_t _pad0[4];
    uint64_t v_in_ptr;
    uint32_t v_in_len;
    uint8_t _pad1[4];
    uint64_t flags_ptr;
    uint32_t flags_len;
    uint8_t _pad2[4];
    uint64_t u_out_ptr;
    uint32_t u_out_len;
    uint8_t _pad3[4];
    uint64_t v_out_ptr;
    uint32_t v_out_len;
    uint32_t width;
    uint32_t height;
};

kernel void fluid_sim(
    constant NjvmParams& params [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]]
) {
    device const float* __restrict u_in = reinterpret_cast<device const float*>(params.u_in_ptr);
    device const float* __restrict v_in = reinterpret_cast<device const float*>(params.v_in_ptr);
    device const uint32_t* __restrict flags = reinterpret_cast<device const uint32_t*>(params.flags_ptr);
    device float* __restrict u_out = reinterpret_cast<device float*>(params.u_out_ptr);
    device float* __restrict v_out = reinterpret_cast<device float*>(params.v_out_ptr);

    uint32_t x = gid.x;
    uint32_t y = gid.y;
    uint32_t w = params.width;
    uint32_t h = params.height;
    if (x >= w || y >= h) {
        return;
    }
    uint32_t idx = y * w + x;
    uint32_t cell_flag = flags[idx];

    if (cell_flag == 1u) {
        u_out[idx] = 0.0f;
        v_out[idx] = 0.0f;
        return;
    }
    if (cell_flag == 2u) {
        u_out[idx] = 1.25f;
        v_out[idx] = 0.0f;
        return;
    }

    if (x > 0u && x + 1u < w && y > 0u && y + 1u < h) {
        float u0 = u_in[idx];
        float v0 = v_in[idx];

        float ul = (flags[idx - 1u] == 1u) ? -u0 : u_in[idx - 1u];
        float ur = (flags[idx + 1u] == 1u) ? -u0 : u_in[idx + 1u];
        float uu = (flags[idx - w] == 1u) ? -u0 : u_in[idx - w];
        float ud = (flags[idx + w] == 1u) ? -u0 : u_in[idx + w];

        float vl = (flags[idx - 1u] == 1u) ? -v0 : v_in[idx - 1u];
        float vr = (flags[idx + 1u] == 1u) ? -v0 : v_in[idx + 1u];
        float vu = (flags[idx - w] == 1u) ? -v0 : v_in[idx - w];
        float vd = (flags[idx + w] == 1u) ? -v0 : v_in[idx + w];

        float lap_u = ul + ur + uu + ud - 4.0f * u0;
        float lap_v = vl + vr + vu + vd - 4.0f * v0;
        float div = 0.5f * ((ur - ul) + (vd - vu));
        float curl = 0.5f * ((vr - vl) - (ud - uu));

        float speed2 = u0 * u0 + v0 * v0;
        float u_cur = u0;
        float v_cur = v0;

        if (speed2 > 0.16f) {
            uint32_t substeps = (speed2 > 0.64f) ? 16u : 8u;
            float dt = 0.015f;
            for (uint32_t s = 0u; s < substeps; s++) {
                float du_dx = (u_cur >= 0.0f) ? (u_cur - ul) : (ur - u_cur);
                float du_dy = (v_cur >= 0.0f) ? (u_cur - uu) : (ud - u_cur);
                float dv_dx = (u_cur >= 0.0f) ? (v_cur - vl) : (vr - v_cur);
                float dv_dy = (v_cur >= 0.0f) ? (v_cur - vu) : (vd - v_cur);

                float eddy = 0.02f + 0.04f * (curl * curl) / (1.0f + speed2);
                u_cur += dt * (-(u_cur * du_dx + v_cur * du_dy) + eddy * lap_u - 0.25f * div);
                v_cur += dt * (-(u_cur * dv_dx + v_cur * dv_dy) + eddy * lap_v - 0.25f * div);
            }
        } else {
            float dt = 0.04f;
            float du_dx = 0.5f * (ur - ul);
            float du_dy = 0.5f * (ud - uu);
            float dv_dx = 0.5f * (vr - vl);
            float dv_dy = 0.5f * (vd - vu);
            u_cur = u0 + dt * (-(u0 * du_dx + v0 * du_dy) + 0.02f * lap_u - 0.2f * div);
            v_cur = v0 + dt * (-(u0 * dv_dx + v0 * dv_dy) + 0.02f * lap_v - 0.2f * div);
        }

        u_out[idx] = u_cur;
        v_out[idx] = v_cur;
        return;
    }

    u_out[idx] = u_in[idx] * 0.95f;
    v_out[idx] = v_in[idx] * 0.95f;
}
