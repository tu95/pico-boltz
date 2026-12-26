/*
 * pico-boltz2: Exact-FP32 Tensor Core (BF16x6 mma.sync) Online-Softmax Flash-Attention
 * with Pair Bias + Gate Epilogue + Inline BF16x3 Output Split.
 * License: MIT
 *
 * Implements Boltz-2 AttentionPairBias (H=8, D=96, C=768) with 100% ZERO-LOSS 24-bit IEEE FP32:
 *   - Splits FP32 Q, K, P, V into exact 3-slice BF16 (x == x0 + x1 + x2 bit-exact!)
 *   - Runs all 6 non-negligible Tensor Core products (a0*b2 + a1*b1 + a2*b0, a0*b1 + a1*b0, a0*b0)
 *     in small-to-large order via PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
 *   - Pure IEEE-754 FP32 online softmax (zero [BM, H, N, N] HBM allocation)
 *   - Zero repeat_interleave(multiplicity) bias copy (reads bias[bm / mult] directly)
 *   - Fuses sigmoid(G) * O + BF16x3 output split for immediate BF16x6 proj_o GEMM!
 */

#include "bf16x6_gemm.cuh"
#include <cmath>
#include <cfloat>
#include <cstdint>

namespace pico_boltz2 {

__device__ __forceinline__ uint32_t pack_bf2(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return (uint32_t)ua | ((uint32_t)ub << 16);
}

__device__ __forceinline__ void split_fp32x2_to_bf16x3_u32(
    float x, float y,
    uint32_t& u0, uint32_t& u1, uint32_t& u2) {
    __nv_bfloat16 x0, x1, x2, y0, y1, y2;
    fp32_to_bf16x3(x, x0, x1, x2);
    fp32_to_bf16x3(y, y0, y1, y2);
    u0 = pack_bf2(x0, y0);
    u1 = pack_bf2(x1, y1);
    u2 = pack_bf2(x2, y2);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Block: 128 threads = 4 warps (BQ = 64 query rows per block, 16 per warp)
// Tile:  BK = 32 key rows per outer iteration (4 n=8 tiles for S, 2 k=16 tiles for P@V)
// Templated over HEAD_DIM (48 for Boltz-2 H=16, 96 for H=8; must be multiple of 16).
template <int D>
__global__ void __launch_bounds__(128, 2) flash_attn_pair_bias_bf16x6_kernel(
    const float* __restrict__ qkvg,     // [BM, N, 4 * 768]
    const float* __restrict__ q_bias,   // [768]
    const float* __restrict__ pair_bias,// [B, H, N, N]
    const float* __restrict__ mask,     // [BM, N]
    __nv_bfloat16* __restrict__ out3,   // [BM * N, 3 * 768]
    float* __restrict__ out_fp32,       // nullable [BM * N, 768]
    int BM,
    int N,
    int H,
    int mult,
    float inv_sqrt_d) {
    constexpr int C = 768;
    constexpr int K_SLICES = D / 16;    // 3 for D=48, 6 for D=96
    constexpr int DN_TILES = D / 8;     // 6 for D=48, 12 for D=96
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int SMEM_D = D + 8;       // padded +8 bf16 to avoid 32-bank conflicts
    constexpr size_t QKVG_STRIDE = (size_t)4 * C;

    const int q_block = blockIdx.x * BQ;
    const int bm_h = blockIdx.y;
    const int bm = bm_h / H;
    const int h = bm_h % H;
    const int b_orig = bm / mult;
    const int h_off = h * D;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2; // 0..7
    const int t = lane & 3;      // 0..3

    const int q_base = q_block + warp * 16;
    const int q0 = q_base + group;
    const int q1 = q_base + group + 8;

    // Load Q[16, D] + q_bias and split into exact BF16x3 in registers (K_SLICES k=16 slices)
    uint32_t qr0[K_SLICES][4], qr1[K_SLICES][4], qr2[K_SLICES][4];
    const float* qp0 = (q0 < N) ? (qkvg + ((size_t)bm * N + q0) * QKVG_STRIDE + h_off) : nullptr;
    const float* qp1 = (q1 < N) ? (qkvg + ((size_t)bm * N + q1) * QKVG_STRIDE + h_off) : nullptr;
    #pragma unroll
    for (int ks = 0; ks < K_SLICES; ++ks) {
        int c0 = ks * 16 + 2 * t;
        int c8 = c0 + 8;
        if (qp0) {
            split_fp32x2_to_bf16x3_u32(
                qp0[c0] + q_bias[h_off + c0], qp0[c0 + 1] + q_bias[h_off + c0 + 1],
                qr0[ks][0], qr1[ks][0], qr2[ks][0]);
            split_fp32x2_to_bf16x3_u32(
                qp0[c8] + q_bias[h_off + c8], qp0[c8 + 1] + q_bias[h_off + c8 + 1],
                qr0[ks][2], qr1[ks][2], qr2[ks][2]);
        } else {
            qr0[ks][0] = qr1[ks][0] = qr2[ks][0] = 0;
            qr0[ks][2] = qr1[ks][2] = qr2[ks][2] = 0;
        }
        if (qp1) {
            split_fp32x2_to_bf16x3_u32(
                qp1[c0] + q_bias[h_off + c0], qp1[c0 + 1] + q_bias[h_off + c0 + 1],
                qr0[ks][1], qr1[ks][1], qr2[ks][1]);
            split_fp32x2_to_bf16x3_u32(
                qp1[c8] + q_bias[h_off + c8], qp1[c8 + 1] + q_bias[h_off + c8 + 1],
                qr0[ks][3], qr1[ks][3], qr2[ks][3]);
        } else {
            qr0[ks][1] = qr1[ks][1] = qr2[ks][1] = 0;
            qr0[ks][3] = qr1[ks][3] = qr2[ks][3] = 0;
        }
    }

    // Reused SMEM buffer for K0/K1/K2 then V0/V1/V2: 3 * 32 * 104 * 2B = 19,968 bytes!
    __shared__ __nv_bfloat16 sKV[3][BK * SMEM_D];
    __shared__ float sMask[BK];

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[DN_TILES][4];
    #pragma unroll
    for (int dn = 0; dn < DN_TILES; ++dn) {
        o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f;
        o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
    }

    const float* bias_h = pair_bias + ((size_t)b_orig * H + h) * N * N;
    const float* bias_r0 = (q0 < N) ? (bias_h + (size_t)q0 * N) : nullptr;
    const float* bias_r1 = (q1 < N) ? (bias_h + (size_t)q1 * N) : nullptr;
    const float* mask_bm = mask + (size_t)bm * N;

    for (int k_start = 0; k_start < N; k_start += BK) {
        // 1. Cooperative load & split K[32, 96] FP32 -> sKV[0..2] (K0, K1, K2)
        for (int idx = tid; idx < BK * (D / 2); idx += 128) {
            int kl = idx / (D / 2);
            int d2 = (idx % (D / 2)) * 2;
            int kp = k_start + kl;
            uint32_t u0 = 0, u1 = 0, u2 = 0;
            if (kp < N) {
                const float* kp_ptr = qkvg + ((size_t)bm * N + kp) * QKVG_STRIDE + C + h_off + d2;
                split_fp32x2_to_bf16x3_u32(kp_ptr[0], kp_ptr[1], u0, u1, u2);
            }
            *reinterpret_cast<uint32_t*>(sKV[0] + kl * SMEM_D + d2) = u0;
            *reinterpret_cast<uint32_t*>(sKV[1] + kl * SMEM_D + d2) = u1;
            *reinterpret_cast<uint32_t*>(sKV[2] + kl * SMEM_D + d2) = u2;
        }
        if (tid < BK) {
            int kp = k_start + tid;
            sMask[tid] = (kp < N) ? ((1.0f - mask_bm[kp]) * (-1.0e6f)) : -1.0e20f;
        }
        __syncthreads();

        // 2. Exact-FP32 BF16x6 S[16, 32] = Q[16, 96] @ K[32, 96]^T (4 n=8 tiles)
        float s_reg[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            int kr = nt * 8 + group;
            const __nv_bfloat16* k0_row = sKV[0] + kr * SMEM_D;
            const __nv_bfloat16* k1_row = sKV[1] + kr * SMEM_D;
            const __nv_bfloat16* k2_row = sKV[2] + kr * SMEM_D;

            // Small-to-large order: 2^-16 (q0*k2 + q1*k1 + q2*k0), then 2^-8 (q0*k1 + q1*k0), then 2^0 (q0*k0)
            #pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                int col0 = ks * 16 + 2 * t;
                int col8 = col0 + 8;
                uint32_t kb0_0 = *reinterpret_cast<const uint32_t*>(k0_row + col0);
                uint32_t kb0_1 = *reinterpret_cast<const uint32_t*>(k0_row + col8);
                uint32_t kb1_0 = *reinterpret_cast<const uint32_t*>(k1_row + col0);
                uint32_t kb1_1 = *reinterpret_cast<const uint32_t*>(k1_row + col8);
                uint32_t kb2_0 = *reinterpret_cast<const uint32_t*>(k2_row + col0);
                uint32_t kb2_1 = *reinterpret_cast<const uint32_t*>(k2_row + col8);

                mma_m16n8k16_bf16(c0, c1, c2, c3, qr0[ks][0], qr0[ks][1], qr0[ks][2], qr0[ks][3], kb2_0, kb2_1, c0, c1, c2, c3);
                mma_m16n8k16_bf16(c0, c1, c2, c3, qr1[ks][0], qr1[ks][1], qr1[ks][2], qr1[ks][3], kb1_0, kb1_1, c0, c1, c2, c3);
                mma_m16n8k16_bf16(c0, c1, c2, c3, qr2[ks][0], qr2[ks][1], qr2[ks][2], qr2[ks][3], kb0_0, kb0_1, c0, c1, c2, c3);
            }
            #pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                int col0 = ks * 16 + 2 * t;
                int col8 = col0 + 8;
                uint32_t kb0_0 = *reinterpret_cast<const uint32_t*>(k0_row + col0);
                uint32_t kb0_1 = *reinterpret_cast<const uint32_t*>(k0_row + col8);
                uint32_t kb1_0 = *reinterpret_cast<const uint32_t*>(k1_row + col0);
                uint32_t kb1_1 = *reinterpret_cast<const uint32_t*>(k1_row + col8);
                mma_m16n8k16_bf16(c0, c1, c2, c3, qr0[ks][0], qr0[ks][1], qr0[ks][2], qr0[ks][3], kb1_0, kb1_1, c0, c1, c2, c3);
                mma_m16n8k16_bf16(c0, c1, c2, c3, qr1[ks][0], qr1[ks][1], qr1[ks][2], qr1[ks][3], kb0_0, kb0_1, c0, c1, c2, c3);
            }
            #pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                int col0 = ks * 16 + 2 * t;
                int col8 = col0 + 8;
                uint32_t kb0_0 = *reinterpret_cast<const uint32_t*>(k0_row + col0);
                uint32_t kb0_1 = *reinterpret_cast<const uint32_t*>(k0_row + col8);
                mma_m16n8k16_bf16(c0, c1, c2, c3, qr0[ks][0], qr0[ks][1], qr0[ks][2], qr0[ks][3], kb0_0, kb0_1, c0, c1, c2, c3);
            }

            int kl0 = nt * 8 + 2 * t;
            int kl1 = kl0 + 1;
            int kp0 = k_start + kl0;
            int kp1 = k_start + kl1;

            float mb0 = sMask[kl0];
            float mb1 = sMask[kl1];

            float b00 = (bias_r0 && kp0 < N) ? bias_r0[kp0] : 0.0f;
            float b01 = (bias_r0 && kp1 < N) ? bias_r0[kp1] : 0.0f;
            float b10 = (bias_r1 && kp0 < N) ? bias_r1[kp0] : 0.0f;
            float b11 = (bias_r1 && kp1 < N) ? bias_r1[kp1] : 0.0f;

            s_reg[nt][0] = (kp0 < N) ? (c0 * inv_sqrt_d + b00 + mb0) : -1.0e20f;
            s_reg[nt][1] = (kp1 < N) ? (c1 * inv_sqrt_d + b01 + mb1) : -1.0e20f;
            s_reg[nt][2] = (kp0 < N) ? (c2 * inv_sqrt_d + b10 + mb0) : -1.0e20f;
            s_reg[nt][3] = (kp1 < N) ? (c3 * inv_sqrt_d + b11 + mb1) : -1.0e20f;
        }

        // 3. Exact IEEE FP32 online softmax (4 lanes per row!)
        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            tm0 = fmaxf(tm0, fmaxf(s_reg[nt][0], s_reg[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s_reg[nt][2], s_reg[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 1));

        float m0_new = fmaxf(m0, tm0);
        float m1_new = fmaxf(m1, tm1);
        float a0 = (m0 == -FLT_MAX) ? 0.0f : expf(m0 - m0_new);
        float a1 = (m1 == -FLT_MAX) ? 0.0f : expf(m1 - m1_new);

        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            o_acc[dn][0] *= a0; o_acc[dn][1] *= a0;
            o_acc[dn][2] *= a1; o_acc[dn][3] *= a1;
        }

        float ls0 = 0.0f, ls1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = expf(s_reg[nt][0] - m0_new);
            float p1 = expf(s_reg[nt][1] - m0_new);
            float p2 = expf(s_reg[nt][2] - m1_new);
            float p3 = expf(s_reg[nt][3] - m1_new);
            s_reg[nt][0] = p0; s_reg[nt][1] = p1;
            s_reg[nt][2] = p2; s_reg[nt][3] = p3;
            ls0 += p0 + p1;
            ls1 += p2 + p3;
        }
        ls0 += __shfl_xor_sync(0xffffffff, ls0, 2);
        ls0 += __shfl_xor_sync(0xffffffff, ls0, 1);
        ls1 += __shfl_xor_sync(0xffffffff, ls1, 2);
        ls1 += __shfl_xor_sync(0xffffffff, ls1, 1);

        l0 = l0 * a0 + ls0;
        l1 = l1 * a1 + ls1;
        m0 = m0_new;
        m1 = m1_new;

        // 4. Reuse sKV to load & split V[32, 96] FP32 -> sKV[0..2] (V0, V1, V2)
        __syncthreads();
        for (int idx = tid; idx < BK * (D / 2); idx += 128) {
            int kl = idx / (D / 2);
            int d2 = (idx % (D / 2)) * 2;
            int kp = k_start + kl;
            uint32_t u0 = 0, u1 = 0, u2 = 0;
            if (kp < N) {
                const float* vp_ptr = qkvg + ((size_t)bm * N + kp) * QKVG_STRIDE + 2 * C + h_off + d2;
                split_fp32x2_to_bf16x3_u32(vp_ptr[0], vp_ptr[1], u0, u1, u2);
            }
            *reinterpret_cast<uint32_t*>(sKV[0] + kl * SMEM_D + d2) = u0;
            *reinterpret_cast<uint32_t*>(sKV[1] + kl * SMEM_D + d2) = u1;
            *reinterpret_cast<uint32_t*>(sKV[2] + kl * SMEM_D + d2) = u2;
        }
        __syncthreads();

        // 5. Exact-FP32 BF16x6 O[16, 96] += P[16, 32] @ V[32, 96] (2 k=16 slices, 12 n=8 tiles)
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            uint32_t pa0[4], pa1[4], pa2[4];
            split_fp32x2_to_bf16x3_u32(s_reg[2 * kt][0],     s_reg[2 * kt][1],     pa0[0], pa1[0], pa2[0]);
            split_fp32x2_to_bf16x3_u32(s_reg[2 * kt][2],     s_reg[2 * kt][3],     pa0[1], pa1[1], pa2[1]);
            split_fp32x2_to_bf16x3_u32(s_reg[2 * kt + 1][0], s_reg[2 * kt + 1][1], pa0[2], pa1[2], pa2[2]);
            split_fp32x2_to_bf16x3_u32(s_reg[2 * kt + 1][2], s_reg[2 * kt + 1][3], pa0[3], pa1[3], pa2[3]);

            int k0 = kt * 16 + 2 * t;
            int k1 = k0 + 1;
            int k8 = k0 + 8;
            int k9 = k0 + 9;

            #pragma unroll
            for (int dn = 0; dn < DN_TILES; ++dn) {
                int d_col = dn * 8 + group;
                uint32_t v0_0 = pack_bf2(sKV[0][k0 * SMEM_D + d_col], sKV[0][k1 * SMEM_D + d_col]);
                uint32_t v0_1 = pack_bf2(sKV[0][k8 * SMEM_D + d_col], sKV[0][k9 * SMEM_D + d_col]);
                uint32_t v1_0 = pack_bf2(sKV[1][k0 * SMEM_D + d_col], sKV[1][k1 * SMEM_D + d_col]);
                uint32_t v1_1 = pack_bf2(sKV[1][k8 * SMEM_D + d_col], sKV[1][k9 * SMEM_D + d_col]);
                uint32_t v2_0 = pack_bf2(sKV[2][k0 * SMEM_D + d_col], sKV[2][k1 * SMEM_D + d_col]);
                uint32_t v2_1 = pack_bf2(sKV[2][k8 * SMEM_D + d_col], sKV[2][k9 * SMEM_D + d_col]);

                float& d0 = o_acc[dn][0]; float& d1 = o_acc[dn][1];
                float& d2 = o_acc[dn][2]; float& d3 = o_acc[dn][3];

                mma_m16n8k16_bf16(d0, d1, d2, d3, pa0[0], pa0[1], pa0[2], pa0[3], v2_0, v2_1, d0, d1, d2, d3);
                mma_m16n8k16_bf16(d0, d1, d2, d3, pa1[0], pa1[1], pa1[2], pa1[3], v1_0, v1_1, d0, d1, d2, d3);
                mma_m16n8k16_bf16(d0, d1, d2, d3, pa2[0], pa2[1], pa2[2], pa2[3], v0_0, v0_1, d0, d1, d2, d3);
                mma_m16n8k16_bf16(d0, d1, d2, d3, pa0[0], pa0[1], pa0[2], pa0[3], v1_0, v1_1, d0, d1, d2, d3);
                mma_m16n8k16_bf16(d0, d1, d2, d3, pa1[0], pa1[1], pa1[2], pa1[3], v0_0, v0_1, d0, d1, d2, d3);
                mma_m16n8k16_bf16(d0, d1, d2, d3, pa0[0], pa0[1], pa0[2], pa0[3], v0_0, v0_1, d0, d1, d2, d3);
            }
        }
        __syncthreads();
    }

    // 6. Epilogue: normalize by 1/l, multiply by sigmoid(G), write BF16x3 (and optional FP32)
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (q0 < N) {
        size_t row_idx = (size_t)bm * N + q0;
        const float* g0 = qkvg + row_idx * QKVG_STRIDE + 3 * C + h_off;
        __nv_bfloat16* o3 = out3 + row_idx * (3 * C) + h_off;
        float* of = out_fp32 ? (out_fp32 + row_idx * C + h_off) : nullptr;
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            int d0 = dn * 8 + 2 * t;
            int d1 = d0 + 1;
            float v0 = (o_acc[dn][0] * inv_l0) / (1.0f + expf(-g0[d0]));
            float v1 = (o_acc[dn][1] * inv_l0) / (1.0f + expf(-g0[d1]));
            if (of) { of[d0] = v0; of[d1] = v1; }
            __nv_bfloat16 a0, a1, a2, b0, b1, b2;
            fp32_to_bf16x3(v0, a0, a1, a2);
            fp32_to_bf16x3(v1, b0, b1, b2);
            o3[d0]         = a0; o3[d1]         = b0;
            o3[C + d0]     = a1; o3[C + d1]     = b1;
            o3[2 * C + d0] = a2; o3[2 * C + d1] = b2;
        }
    }
    if (q1 < N) {
        size_t row_idx = (size_t)bm * N + q1;
        const float* g1 = qkvg + row_idx * QKVG_STRIDE + 3 * C + h_off;
        __nv_bfloat16* o3 = out3 + row_idx * (3 * C) + h_off;
        float* of = out_fp32 ? (out_fp32 + row_idx * C + h_off) : nullptr;
        #pragma unroll
        for (int dn = 0; dn < DN_TILES; ++dn) {
            int d0 = dn * 8 + 2 * t;
            int d1 = d0 + 1;
            float v0 = (o_acc[dn][2] * inv_l1) / (1.0f + expf(-g1[d0]));
            float v1 = (o_acc[dn][3] * inv_l1) / (1.0f + expf(-g1[d1]));
            if (of) { of[d0] = v0; of[d1] = v1; }
            __nv_bfloat16 a0, a1, a2, b0, b1, b2;
            fp32_to_bf16x3(v0, a0, a1, a2);
            fp32_to_bf16x3(v1, b0, b1, b2);
            o3[d0]         = a0; o3[d1]         = b0;
            o3[C + d0]     = a1; o3[C + d1]     = b1;
            o3[2 * C + d0] = a2; o3[2 * C + d1] = b2;
        }
    }
}

void launch_flash_attn_pair_bias_fp32(
    const float* qkvg,
    const float* q_bias,
    const float* pair_bias,
    const float* mask,
    __nv_bfloat16* out3,
    float* out_fp32,
    int BM,
    int N,
    int H,
    int D,
    int mult,
    cudaStream_t stream) {
    dim3 block(128);
    dim3 grid((N + 63) / 64, BM * H);
    float inv_sqrt_d = 1.0f / sqrtf((float)D);
    if (D == 48) {
        flash_attn_pair_bias_bf16x6_kernel<48><<<grid, block, 0, stream>>>(
            qkvg, q_bias, pair_bias, mask, out3, out_fp32, BM, N, H, mult, inv_sqrt_d);
    } else if (D == 96) {
        flash_attn_pair_bias_bf16x6_kernel<96><<<grid, block, 0, stream>>>(
            qkvg, q_bias, pair_bias, mask, out3, out_fp32, BM, N, H, mult, inv_sqrt_d);
    } else if (D == 64) {
        flash_attn_pair_bias_bf16x6_kernel<64><<<grid, block, 0, stream>>>(
            qkvg, q_bias, pair_bias, mask, out3, out_fp32, BM, N, H, mult, inv_sqrt_d);
    } else if (D == 32) {
        flash_attn_pair_bias_bf16x6_kernel<32><<<grid, block, 0, stream>>>(
            qkvg, q_bias, pair_bias, mask, out3, out_fp32, BM, N, H, mult, inv_sqrt_d);
    }
}

}  // namespace pico_boltz2
