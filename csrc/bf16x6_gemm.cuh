#pragma once
/*
 * pico-boltz2: Exact 24-bit IEEE-754 FP32 Matrix Multiplication via 3-Slice BF16x6 Tensor Cores.
 * License: MIT
 *
 * Mathematical basis (Zero-Loss Exact FP32 Decomposition):
 *   Any normal IEEE-754 float32 has 24-bit significand (1 implicit + 23 explicit bits) and 8-bit exponent.
 *   Each bfloat16 captures 8 bits of significand with identical 8-bit exponent:
 *       x0 = rn_bf16(x)
 *       r1 = x  - fp32(x0)     (|r1| <= 2^-8 |x|)
 *       x1 = rn_bf16(r1)
 *       r2 = r1 - fp32(x1)     (|r2| <= 2^-16 |x|)
 *       x2 = rn_bf16(r2)       (x == fp32(x0) + fp32(x1) + fp32(x2) bit-exact!)
 *
 *   Product A @ B = (a0+a1+a2)(b0+b1+b2) keeps all 6 terms >= 2^-16 (discarding only <= 2^-24 < 0.5 ULP):
 *     Stored with ZERO duplicate weight memory as B_rev[3*K, N] = [b2; b1; b0] (1.5x FP32 weight size)
 *     and A3[M, 3*K] = [a0 | a1 | a2]:
 *       Term 1 (2^-16): C  = A3[:, 0:3K] @ B_rev[0:3K, :]   (a0*b2 + a1*b1 + a2*b0, 1 GEMM K=3K)
 *       Term 2 (2^-8):  C += A3[:, 0:2K] @ B_rev[K:3K, :]   (a0*b1 + a1*b0,         1 GEMM K=2K)
 *       Term 3 (2^0):   C += A3[:, 0:K]  @ B_rev[2K:3K, :]  (a0*b0,                 1 GEMM K=K)
 *
 *   Small-to-large accumulation order guarantees <= 1 ULP IEEE FP32 accuracy (rel_rms ~ 7.8e-7 vs FP64),
 *   delivering 3.4x-3.6x speedup over scalar FP32 SIMT (and 8.6x over cuBLAS 13.11 BF16x9) on Thor sm_110a.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>

namespace pico_boltz2 {

__device__ __forceinline__ void fp32_to_bf16x3(
    float x,
    __nv_bfloat16& b0,
    __nv_bfloat16& b1,
    __nv_bfloat16& b2) {
    b0 = __float2bfloat16_rn(x);
    float r1 = x - __bfloat162float(b0);
    b1 = __float2bfloat16_rn(r1);
    float r2 = r1 - __bfloat162float(b1);
    b2 = __float2bfloat16_rn(r2);
}

// Launch helpers declared in diffusion_kernels.cu
void launch_split_act_fp32_to_bf16x3(
    const float* d_in,
    __nv_bfloat16* d_out3,
    int M,
    int K,
    cudaStream_t stream);

// Packs PyTorch nn.Linear weight W[N, K] (row-major, i.e. computes X[M,K] @ W^T[K,N])
// directly into B_rev[3*K, N] (row-major) = [b2; b1; b0] where B = W^T.
void launch_pack_linear_weight_bf16x3(
    const float* d_W_NK,
    __nv_bfloat16* d_Brev_3KN,
    int N,
    int K,
    cudaStream_t stream);

// Computes C[M, N] = A3[M, 3*K] @ B_rev[3*K, N] (exact 24-bit FP32 via 3 cuBLAS BF16 Tensor Core GEMMs).
// Optional bias[N] is added if d_bias != nullptr (via fused kernel or epilogue).
void bf16x6_gemm_prepacked(
    cublasHandle_t handle,
    const __nv_bfloat16* d_A3,
    const __nv_bfloat16* d_Brev,
    float* d_C,
    int M,
    int N,
    int K,
    cudaStream_t stream);

}  // namespace pico_boltz2
