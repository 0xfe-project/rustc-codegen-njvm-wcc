#![no_std]

use njvm_gpu::prelude::*;

gpu_panic_handler!();

#[gpu_shared]
static SH_Q: Shared<f32, 256> = Shared::new();

#[gpu_shared]
static SH_K: Shared<f32, 256> = Shared::new();

#[gpu_shared]
static SH_V: Shared<f32, 256> = Shared::new();

#[gpu_shared]
static SH_S: Shared<f32, 64> = Shared::new();

/// Deterministic range-reduced fast exp(x) for Softmax (identical across Rust, native MSL, native SPIR-V).
macro_rules! fast_exp {
    ($x:expr) => {{
        let _x: f32 = $x;
        let _xc = if _x < -80.0 {
            -80.0
        } else if _x > 80.0 {
            80.0
        } else {
            _x
        };
        let _z = _xc * 1.44269504f32;
        let _n_i = _z as i32;
        let _n = if (_n_i as f32) > _z { _n_i - 1 } else { _n_i };
        let _f = _z - (_n as f32);
        let _p = 1.0f32
            + _f * (0.69314718f32
                + _f * (0.24022651f32 + _f * (0.05550411f32 + _f * 0.00961813f32)));
        let _scale = f32::from_bits(((_n + 127) as u32) << 23);
        _p * _scale
    }};
}

#[gpu_kernel(workgroup = [32, 8, 1])]
pub fn attention_tiled(
    q: Buffer<f32>,
    k: Buffer<f32>,
    v: Buffer<f32>,
    mut o: BufferMut<f32>,
    seq_len: u32,
    num_heads: u32,
) {
    let lx = gpu::local_id().x;
    let ly = gpu::local_id().y;
    let wg_x = gpu::workgroup_id().x;
    let head = gpu::workgroup_id().y;

    if head >= num_heads {
        return;
    }

    let blx = Bounded::<32>::clamped(lx);
    let bly = Bounded::<8>::clamped(ly);
    let q_row = wg_x * 8 + ly;
    let head_base = head * seq_len * 32;

    let qv = if q_row < seq_len {
        q.get((head_base + q_row * 32 + lx) as usize).unwrap_or(0.0)
    } else {
        0.0
    };
    SH_Q.store_2d(bly, blx, qv);
    sync::workgroup();

    let scale = 0.176776695f32;
    let mut m_i = -1.0e30f32;
    let mut l_i = 0.0f32;
    let mut o_acc = 0.0f32;

    let tiles = seq_len / 8;
    let mut t: u32 = 0;
    while t < tiles {
        let k_row = t * 8 + ly;
        let kv_idx = (head_base + k_row * 32 + lx) as usize;
        let kv = k.get(kv_idx).unwrap_or(0.0);
        let vv = v.get(kv_idx).unwrap_or(0.0);
        SH_K.store_2d(bly, blx, kv);
        SH_V.store_2d(bly, blx, vv);
        sync::workgroup();

        if let Some(bj) = Bounded::<8>::new(lx) {
            let mut dot = 0.0f32;
            let mut d: u32 = 0;
            while let Some(bd) = Bounded::<32>::new(d) {
                dot += SH_Q.load_2d(bly, bd) * SH_K.load_2d(bj, bd);
                d += 1;
            }
            SH_S.store_2d(bly, bj, dot * scale);
        }
        sync::workgroup();

        let mut tile_max = m_i;
        let mut j: u32 = 0;
        while let Some(bj) = Bounded::<8>::new(j) {
            let s = SH_S.load_2d(bly, bj);
            if s > tile_max {
                tile_max = s;
            }
            j += 1;
        }

        let alpha = fast_exp!(m_i - tile_max);
        o_acc *= alpha;
        l_i *= alpha;

        let mut j2: u32 = 0;
        while let Some(bj) = Bounded::<8>::new(j2) {
            let p = fast_exp!(SH_S.load_2d(bly, bj) - tile_max);
            l_i += p;
            o_acc += p * SH_V.load_2d(bj, blx);
            j2 += 1;
        }
        m_i = tile_max;

        sync::workgroup();
        t += 1;
    }

    if q_row < seq_len {
        let out_val = if l_i > 0.0 { o_acc / l_i } else { 0.0 };
        o.set((head_base + q_row * 32 + lx) as usize, out_val);
    }
}
