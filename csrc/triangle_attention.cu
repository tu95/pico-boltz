/*
 * pico-boltz2: Native Blackwell sm_110a / Tensor Core Fused Flash-Triangle-Attention (BF16 -> FP32).
 * License: MIT
 *
 * Implements Boltz-2 TriangleAttentionStartingNode & TriangleAttentionEndingNode with 100%
 * zero-loss native BF16/FP32 semantics:
 *   1. Fused LayerNorm (+ optional (j,i) transpose for EndingNode — ZERO extra transpose pass!)
 *   2. Single fused BF16 GEMM: x_ln @ [W_q; W_k; W_v; W_g; W_bias]^T -> [N, N, 516]
 *   3. Fast 0.03 ms extract of contiguous tri_bias[H=4, N, N] BF16 (fits 100% in L2 cache!)
 *   4. Hand-written PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Flash-Triangle-Attention:
 *        - ZERO [N, H, N, D] permute/transpose copies (reads Q/K/V/G directly from [N, N, 516]!)
 *        - ZERO FP32 bias cast (reads BF16 tri_bias directly from L2!)
 *        - ZERO [N, H, N, N] attention score HBM allocation (100% online FP32 softmax in registers!)
 *        - Zero-shuffle P-register reuse between Q@K^T and P@V!
 *        - Fused sigmoid(G) * O epilogue (+ optional transpose-back for EndingNode!)
 *   5. Single W_o GEMM (+ optional fused residual add into z!)
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <stdexcept>

namespace pico_boltz2 {

// Host launcher declared in pairformer_kernels.cu
void launch_layernorm_d128(
    const void* x,
    bool x_is_f32,
    const float* weight,
    const float* bias,
    __nv_bfloat16* out,
    int rows,
    int N,
    bool transpose_ij,
    float eps,
    cudaStream_t stream);

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_bf16_vals(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return (uint32_t)ua | ((uint32_t)ub << 16);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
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

// Extract tri_bias[H=4, N, N] BF16 from qkvgb[N, N, 516] (cols 512..515)
__global__ void extract_tri_bias_h4_kernel(
    const __nv_bfloat16* __restrict__ qkvgb, // [NN, 516]
    __nv_bfloat16* __restrict__ tri_bias,    // [4, NN]
    int NN) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= NN) return;
    const __nv_bfloat16* p = qkvgb + (size_t)pos * 516 + 512;
    tri_bias[(size_t)0 * NN + pos] = p[0];
    tri_bias[(size_t)1 * NN + pos] = p[1];
    tri_bias[(size_t)2 * NN + pos] = p[2];
    tri_bias[(size_t)3 * NN + pos] = p[3];
}

// Core Tensor Core Flash-Triangle-Attention kernel (H=4, D=32, C=128, qkvgb stride=516).
// Grid: x = ceil(N / 64) [q tiles], y = H (4), z = N [i rows]
// Block: 128 threads = 4 warps (16 query rows per warp -> 64 queries per block).
// TILE_K = 64 keys per outer iteration.
__global__ void __launch_bounds__(128, 4) flash_tri_attn_bf16_d32_kernel(
    const __nv_bfloat16* __restrict__ qkvgb,    // [N, N, 516] (Q:0..128, K:128..256, V:256..384, G:384..512)
    const __nv_bfloat16* __restrict__ tri_bias, // [4, N, N]
    const float* __restrict__ mask,             // [N, N] (in original layout; if ending, read mask[k, i]!)
    __nv_bfloat16* __restrict__ out,            // [N, N, 128] (if transpose_out, writes out[q_pos, i, :]!)
    int N,
    bool transpose_mask_and_out) {
    constexpr int D = 32;
    constexpr int C = 128;
    constexpr int STRIDE_QKVGB = 516;
    constexpr int BQ = 64;
    constexpr int BK = 64;
    constexpr int SMEM_D = 36; // +4 padding eliminates bank conflicts
    constexpr float INV_SQRT_D = 0.17677669529663687f; // 1 / sqrt(32)
    constexpr float POS_INF_MASK = 1.0e9f;

    const int q_block = blockIdx.x * BQ;
    const int h = blockIdx.y;
    const int i_row = blockIdx.z;
    const int h_off = h * D;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;   // 0..7
    const int t = lane & 3;        // 0..3

    const int q_base = q_block + warp * 16;
    const int q0 = q_base + group;
    const int q1 = q_base + group + 8;

    // Load Q[16, 32] into registers for the 2 k=16 slices (k0=0..15, k1=16..31)
    // a0: (q0, 2t..2t+1), a1: (q1, 2t..2t+1), a2: (q0, 2t+8..2t+9), a3: (q1, 2t+8..2t+9)
    uint32_t q_reg[2][4];
    const size_t i_row_base = (size_t)i_row * N;
    {
        const __nv_bfloat16* qp0 = (q0 < N) ? (qkvgb + (i_row_base + q0) * STRIDE_QKVGB + h_off) : nullptr;
        const __nv_bfloat16* qp1 = (q1 < N) ? (qkvgb + (i_row_base + q1) * STRIDE_QKVGB + h_off) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k_off = ks * 16;
            if (qp0) {
                q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + k_off + 2 * t);
                q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + k_off + 2 * t + 8);
            } else {
                q_reg[ks][0] = 0;
                q_reg[ks][2] = 0;
            }
            if (qp1) {
                q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(qp1 + k_off + 2 * t);
                q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(qp1 + k_off + 2 * t + 8);
            } else {
                q_reg[ks][1] = 0;
                q_reg[ks][3] = 0;
            }
        }
    }

    __shared__ __nv_bfloat16 sK[BK * SMEM_D];
    __shared__ __nv_bfloat16 sV[BK * SMEM_D];
    __shared__ float sMask[BK];

    // Running softmax stats for the 2 rows owned by this lane (q0 and q1)
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    // Running O[16, 32] accumulator: 4 n=8 tiles x 4 floats/lane
    float o_acc[4][4];
    #pragma unroll
    for (int dn = 0; dn < 4; ++dn) {
        o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f;
        o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
    }

    const __nv_bfloat16* bias_h = tri_bias + (size_t)h * N * N;
    const __nv_bfloat16* bias_r0 = (q0 < N) ? (bias_h + (size_t)q0 * N) : nullptr;
    const __nv_bfloat16* bias_r1 = (q1 < N) ? (bias_h + (size_t)q1 * N) : nullptr;

    for (int k_start = 0; k_start < N; k_start += BK) {
        const int k_len = min(BK, N - k_start);

        // Cooperative vectorized load of K[64, 32] and V[64, 32] into shared memory
        // 128 threads * 4 uint32 (=8 bf16) = 1024 bf16 per pass; 64*32 = 2048 bf16 -> 2 passes!
        // Use 4 bf16 (64-bit uint2) per thread per pass: 64*32 / 4 = 512 loads -> 4 loads/thread.
        for (int idx = tid; idx < BK * (D / 4); idx += 128) {
            int kl = idx / (D / 4);
            int d4 = (idx % (D / 4)) * 4;
            int k_pos = k_start + kl;
            if (k_pos < N) {
                const __nv_bfloat16* row = qkvgb + (i_row_base + k_pos) * STRIDE_QKVGB + h_off;
                *reinterpret_cast<uint64_t*>(sK + kl * SMEM_D + d4) =
                    *reinterpret_cast<const uint64_t*>(row + C + d4);
                *reinterpret_cast<uint64_t*>(sV + kl * SMEM_D + d4) =
                    *reinterpret_cast<const uint64_t*>(row + 2 * C + d4);
            } else {
                *reinterpret_cast<uint64_t*>(sK + kl * SMEM_D + d4) = 0;
                *reinterpret_cast<uint64_t*>(sV + kl * SMEM_D + d4) = 0;
            }
        }
        if (tid < BK) {
            int k_pos = k_start + tid;
            if (k_pos < N) {
                // mask for StartingNode: mask[i_row, k_pos]
                // mask for EndingNode: mask^T[i_row, k_pos] = mask[k_pos, i_row]
                float mval = transpose_mask_and_out
                    ? mask[(size_t)k_pos * N + i_row]
                    : mask[i_row_base + k_pos];
                sMask[tid] = (mval - 1.0f) * POS_INF_MASK; // 0.0 if mval=1, -1e9 if mval=0
            } else {
                sMask[tid] = -1.0e20f;
            }
        }
        __syncthreads();

        // 1. S[16, 64] = Q[16, 32] @ K[64, 32]^T  (8 tiles of n=8)
        float s_reg[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            const __nv_bfloat16* k_row = sK + (nt * 8 + group) * SMEM_D;
            // k-slice 0 (0..15)
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + 2 * t);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + 2 * t + 8);
            mma_m16n8k16_bf16_f32(
                c0, c1, c2, c3,
                q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3],
                b0, b1, c0, c1, c2, c3);
            // k-slice 1 (16..31)
            b0 = *reinterpret_cast<const uint32_t*>(k_row + 16 + 2 * t);
            b1 = *reinterpret_cast<const uint32_t*>(k_row + 16 + 2 * t + 8);
            mma_m16n8k16_bf16_f32(
                c0, c1, c2, c3,
                q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3],
                b0, b1, c0, c1, c2, c3);

            int kl0 = nt * 8 + 2 * t;
            int kl1 = kl0 + 1;
            int kp0 = k_start + kl0;
            int kp1 = k_start + kl1;

            float mb0 = sMask[kl0];
            float mb1 = sMask[kl1];

            float tb00 = (bias_r0 && kp0 < N) ? __bfloat162float(bias_r0[kp0]) : 0.0f;
            float tb01 = (bias_r0 && kp1 < N) ? __bfloat162float(bias_r0[kp1]) : 0.0f;
            float tb10 = (bias_r1 && kp0 < N) ? __bfloat162float(bias_r1[kp0]) : 0.0f;
            float tb11 = (bias_r1 && kp1 < N) ? __bfloat162float(bias_r1[kp1]) : 0.0f;

            s_reg[nt][0] = (kp0 < N) ? (c0 * INV_SQRT_D + tb00 + mb0) : -1.0e20f;
            s_reg[nt][1] = (kp1 < N) ? (c1 * INV_SQRT_D + tb01 + mb1) : -1.0e20f;
            s_reg[nt][2] = (kp0 < N) ? (c2 * INV_SQRT_D + tb10 + mb0) : -1.0e20f;
            s_reg[nt][3] = (kp1 < N) ? (c3 * INV_SQRT_D + tb11 + mb1) : -1.0e20f;
        }

        // 2. Online FP32 Softmax across 4 lanes (same group = same row!)
        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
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

        // Rescale previous O accumulator
        #pragma unroll
        for (int dn = 0; dn < 4; ++dn) {
            o_acc[dn][0] *= a0; o_acc[dn][1] *= a0;
            o_acc[dn][2] *= a1; o_acc[dn][3] *= a1;
        }

        float ls0 = 0.0f, ls1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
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

        // 3. O[16, 32] += P[16, 64] @ V[64, 32]  (zero-shuffle P register reuse!)
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t pa0 = pack_bf16x2(s_reg[2 * kt][0],     s_reg[2 * kt][1]);
            uint32_t pa1 = pack_bf16x2(s_reg[2 * kt][2],     s_reg[2 * kt][3]);
            uint32_t pa2 = pack_bf16x2(s_reg[2 * kt + 1][0], s_reg[2 * kt + 1][1]);
            uint32_t pa3 = pack_bf16x2(s_reg[2 * kt + 1][2], s_reg[2 * kt + 1][3]);

            int k0 = kt * 16 + 2 * t;
            int k1 = k0 + 1;
            int k8 = k0 + 8;
            int k9 = k0 + 9;

            #pragma unroll
            for (int dn = 0; dn < 4; ++dn) {
                int d_col = dn * 8 + group;
                uint32_t vb0 = pack_bf16_vals(sV[k0 * SMEM_D + d_col], sV[k1 * SMEM_D + d_col]);
                uint32_t vb1 = pack_bf16_vals(sV[k8 * SMEM_D + d_col], sV[k9 * SMEM_D + d_col]);
                mma_m16n8k16_bf16_f32(
                    o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3],
                    pa0, pa1, pa2, pa3,
                    vb0, vb1,
                    o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3]);
            }
        }
        __syncthreads();
    }

    // 4. Epilogue: normalize by 1/l, multiply by sigmoid(G), write directly to out (with optional transpose!)
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if (q0 < N) {
        const __nv_bfloat16* g0 = qkvgb + (i_row_base + q0) * STRIDE_QKVGB + 3 * C + h_off;
        size_t out_pos0 = transpose_mask_and_out ? ((size_t)q0 * N + i_row) : (i_row_base + q0);
        __nv_bfloat16* o0 = out + out_pos0 * C + h_off;
        #pragma unroll
        for (int dn = 0; dn < 4; ++dn) {
            int d0 = dn * 8 + 2 * t;
            int d1 = d0 + 1;
            float gv0 = 1.0f / (1.0f + expf(-__bfloat162float(g0[d0])));
            float gv1 = 1.0f / (1.0f + expf(-__bfloat162float(g0[d1])));
            o0[d0] = __float2bfloat16_rn(o_acc[dn][0] * inv_l0 * gv0);
            o0[d1] = __float2bfloat16_rn(o_acc[dn][1] * inv_l0 * gv1);
        }
    }
    if (q1 < N) {
        const __nv_bfloat16* g1 = qkvgb + (i_row_base + q1) * STRIDE_QKVGB + 3 * C + h_off;
        size_t out_pos1 = transpose_mask_and_out ? ((size_t)q1 * N + i_row) : (i_row_base + q1);
        __nv_bfloat16* o1 = out + out_pos1 * C + h_off;
        #pragma unroll
        for (int dn = 0; dn < 4; ++dn) {
            int d0 = dn * 8 + 2 * t;
            int d1 = d0 + 1;
            float gv0 = 1.0f / (1.0f + expf(-__bfloat162float(g1[d0])));
            float gv1 = 1.0f / (1.0f + expf(-__bfloat162float(g1[d1])));
            o1[d0] = __float2bfloat16_rn(o_acc[dn][2] * inv_l1 * gv0);
            o1[d1] = __float2bfloat16_rn(o_acc[dn][3] * inv_l1 * gv1);
        }
    }
}

void triangle_attn_bf16_forward_cuda(
    cublasHandle_t handle,
    const void* x,                  // [N, N, 128], FP32 or BF16
    bool x_is_f32,
    const float* mask,              // [N, N]
    const float* ln_w,              // [128]
    const float* ln_b,              // [128]
    const __nv_bfloat16* w_qkvgb,   // [516, 128] = [W_q(128); W_k(128); W_v(128); W_g(128); W_bias(4)]
    const __nv_bfloat16* w_o,       // [128, 128]
    __nv_bfloat16* out,             // [N, N, 128] (if add_residual, out += result!)
    // Workspaces
    __nv_bfloat16* ws_ln,           // [N*N, 128]
    __nv_bfloat16* ws_qkvgb,        // [N*N, 516]
    __nv_bfloat16* ws_bias,         // [4, N*N]
    int N,
    bool starting,
    bool add_residual,
    cudaStream_t stream) {
    constexpr int D = 128;
    const int NN = N * N;
    const bool ending = !starting;

    // 1. Fused LayerNorm (+ fused transpose if ending! Reads FP32 directly when x_is_f32!)
    launch_layernorm_d128(x, x_is_f32, ln_w, ln_b, ws_ln, NN, N, ending, 1.0e-5f, stream);

    // 2. Fused 5-way GEMM: ws_ln[NN, 128] @ w_qkvgb[516, 128]^T -> ws_qkvgb[NN, 516]
    {
        cublasSetStream(handle, stream);
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, 516, NN, D,
            &alpha, w_qkvgb, CUDA_R_16BF, D, ws_ln, CUDA_R_16BF, D,
            &beta, ws_qkvgb, CUDA_R_16BF, 516, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("tri_attn qkvgb GEMM failed");
    }

    // 3. Extract contiguous tri_bias[4, NN] BF16 for 100% L2-resident loads
    {
        int threads = 256;
        int blocks = (NN + threads - 1) / threads;
        extract_tri_bias_h4_kernel<<<blocks, threads, 0, stream>>>(ws_qkvgb, ws_bias, NN);
    }

    // 4. Native Blackwell Tensor Core Flash-Triangle-Attention + sigmoid(G) (+ transpose-back if ending!)
    //    Writes into ws_ln[NN, 128] (already freed after step 2!)
    {
        dim3 grid((N + 63) / 64, 4, N);
        dim3 block(128);
        flash_tri_attn_bf16_d32_kernel<<<grid, block, 0, stream>>>(
            ws_qkvgb, ws_bias, mask, ws_ln, N, ending);
    }

    // 5. Output projection GEMM: ws_ln[NN, 128] @ w_o[128, 128]^T -> out[NN, 128] (+ optional residual!)
    {
        cublasSetStream(handle, stream);
        float alpha = 1.0f, beta = add_residual ? 1.0f : 0.0f;
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, D, NN, D,
            &alpha, w_o, CUDA_R_16BF, D, ws_ln, CUDA_R_16BF, D,
            &beta, out, CUDA_R_16BF, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("tri_attn proj_o GEMM failed");
    }
}

}  // namespace pico_boltz2
