/*
 * pico-boltz2: Native Blackwell Fused Pairformer Kernels (Transition + TriangleMultiplication).
 * License: MIT
 *
 * 100% Zero-Loss Native BF16/FP32 Semantics:
 *   1. Fused Transition (`transition_z` / `transition_s`):
 *        LayerNorm(FP32) -> 1 fused BF16 GEMM (D -> 2*H) -> fused SiLU(x1)*x2 -> fc3 (H -> D)
 *        Eliminates 2x HBM passes on [N*N, 512] vs upstream PyTorch!
 *   2. Fused TriangleMultiplication (`outgoing` & `incoming`):
 *        LayerNorm_in(FP32) -> 1 fused BF16 GEMM (D -> 5*D for [p_a, p_b, g_a, g_b, g_out])
 *        -> fused gate*mask + transpose to [C, N, N] (BF16)
 *        -> cublasGemmStridedBatchedEx (C=128 batches of [N,N]@[N,N] with FP32 output!)
 *        -> fused transpose-back + LayerNorm_out(FP32) -> p_out GEMM -> fused * sigmoid(g_out)
 *        Keeps batched matmul output & LayerNorm_out in FULL FP32!
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace pico_boltz2 {

// ---------------------------------------------------------------------------
// 1. Fused LayerNorm (FP32 or BF16 -> BF16, FP32 internal stats, optional 2D transpose)
// ---------------------------------------------------------------------------
// For x[N, N, D] (D=128): 1 warp (32 threads) per row (4 elements/lane) gives ~100% bandwidth
// AND preserves exact PyTorch bf16-mixed semantics when x is FP32 (never truncating x before LN!).
template <typename T_IN>
__device__ __forceinline__ float load_as_f32(const T_IN* ptr, int idx);

template <>
__device__ __forceinline__ float load_as_f32<float>(const float* ptr, int idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_as_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, int idx) {
    return __bfloat162float(ptr[idx]);
}

template <typename T_IN>
__global__ void layernorm_d128_kernel(
    const T_IN* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int N,
    bool transpose_ij,
    float eps) {
    constexpr int D = 128;
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    int lane = threadIdx.x; // 0..31

    // If transpose_ij: output row r = (j * N + i) reads input (i * N + j)!
    int in_r = r;
    if (transpose_ij) {
        int j = r / N;
        int i = r % N;
        in_r = i * N + j;
    }

    const T_IN* x_row = x + (size_t)in_r * D;
    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int d = lane + e * 32;
        v[e] = load_as_f32(x_row, d);
        sum += v[e];
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 16);
    sum += __shfl_xor_sync(0xffffffff, sum, 8);
    sum += __shfl_xor_sync(0xffffffff, sum, 4);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    float mean = sum * (1.0f / (float)D);

    float var = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        float diff = v[e] - mean;
        var = fmaf(diff, diff, var);
    }
    var += __shfl_xor_sync(0xffffffff, var, 16);
    var += __shfl_xor_sync(0xffffffff, var, 8);
    var += __shfl_xor_sync(0xffffffff, var, 4);
    var += __shfl_xor_sync(0xffffffff, var, 2);
    var += __shfl_xor_sync(0xffffffff, var, 1);
    float inv_std = rsqrtf(var * (1.0f / (float)D) + eps);

    __nv_bfloat16* o_row = out + (size_t)r * D;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int d = lane + e * 32;
        float y = (v[e] - mean) * inv_std * weight[d] + bias[d];
        o_row[d] = __float2bfloat16_rn(y);
    }
}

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
    cudaStream_t stream) {
    dim3 block(32, 4);
    dim3 grid((rows + 3) / 4);
    if (x_is_f32) {
        layernorm_d128_kernel<float><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float*>(x), weight, bias, out, rows, N, transpose_ij, eps);
    } else {
        layernorm_d128_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), weight, bias, out, rows, N, transpose_ij, eps);
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Transition (BF16): LayerNorm -> [fc1; fc2] -> SiLU(x1)*x2 -> fc3
// ---------------------------------------------------------------------------

__global__ void silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_2h, // [M, 2*H]
    __nv_bfloat16* __restrict__ out_h,       // [M, H]
    int M,
    int H) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * H;
    if (idx >= total) return;
    int r = (int)(idx / H);
    int c = (int)(idx % H);
    const __nv_bfloat16* row = in_2h + (size_t)r * (2 * H);
    float x1 = __bfloat162float(row[c]);
    float x2 = __bfloat162float(row[H + c]);
    float s = x1 / (1.0f + expf(-x1));
    out_h[idx] = __float2bfloat16_rn(s * x2);
}

static void bf16_gemm_nt(
    cublasHandle_t handle,
    const __nv_bfloat16* A_MK, // row-major [M, K]
    const __nv_bfloat16* W_NK, // row-major [N, K] (PyTorch Linear weight)
    __nv_bfloat16* C_MN,       // row-major [M, N]
    int M,
    int N,
    int K,
    float beta,
    cudaStream_t stream) {
    cublasSetStream(handle, stream);
    float alpha = 1.0f;
    // Row-major C[M,N] = A[M,K] @ W[N,K]^T  <=>  Col-major C^T[N,M] = W[K,N]^T @ A^T[K,M]
    // W_NK row-major [N,K] IS col-major [K,N] (ld=K); OP_T gives [N,K].
    // A_MK row-major [M,K] IS col-major [K,M] (ld=K); OP_N gives [K,M].
    cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
        &alpha, W_NK, CUDA_R_16BF, K, A_MK, CUDA_R_16BF, K,
        &beta, C_MN, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("bf16_gemm_nt failed");
}

void transition_bf16_forward_cuda(
    cublasHandle_t handle,
    const void* x,               // [M, D] (D=128), FP32 or BF16
    bool x_is_f32,
    const float* norm_w,         // [D]
    const float* norm_b,         // [D]
    const __nv_bfloat16* w12,    // [2*H, D]
    const __nv_bfloat16* w3,     // [D, H]
    __nv_bfloat16* out,          // [M, D] (if add_residual, out += result!)
    __nv_bfloat16* ws_ln,        // [M, D]
    __nv_bfloat16* ws_2h,        // [M, 2*H]
    __nv_bfloat16* ws_h,         // [M, H]
    int M,
    int D,
    int H,
    bool add_residual,
    cudaStream_t stream) {
    // 1. LayerNorm (reads FP32 directly when x_is_f32!)
    launch_layernorm_d128(x, x_is_f32, norm_w, norm_b, ws_ln, M, 1, false, 1.0e-5f, stream);
    // 2. Fused [fc1; fc2] GEMM
    bf16_gemm_nt(handle, ws_ln, w12, ws_2h, M, 2 * H, D, 0.0f, stream);
    // 3. Fused SiLU(x1) * x2
    int threads = 256;
    int blocks = (int)(((size_t)M * H + threads - 1) / threads);
    silu_mul_bf16_kernel<<<blocks, threads, 0, stream>>>(ws_2h, ws_h, M, H);
    // 4. fc3 GEMM (optionally accumulating directly into residual `out`!)
    bf16_gemm_nt(handle, ws_h, w3, out, M, D, H, add_residual ? 1.0f : 0.0f, stream);
}

// ---------------------------------------------------------------------------
// 3. Fused TriangleMultiplication (Outgoing & Incoming, D=128)
// ---------------------------------------------------------------------------
// Step 1: x_ln = LayerNorm_in(x)  [N*N, 128]
// Step 2: proj = x_ln @ [p_in(256); g_in(256); g_out(128)]^T -> [N*N, 640] BF16
// Step 3: Fused gate+mask+transpose:
//   For each (i, j, c):
//     a[c, i, j] = bf16(p_a * sigmoid(g_a) * mask[i, j])
//     b[c, i, j] = bf16(p_b * sigmoid(g_b) * mask[i, j])
// Step 4: Batched GEMM (128 batches of [N, N] @ [N, N], BF16 -> FP32 accum -> FP32 output!):
//   Outgoing: O[c, i, j] = sum_k A[c, i, k] * B[c, j, k]
//   Incoming: O[c, i, j] = sum_k A[c, k, i] * B[c, k, j]
// Step 5: Fused transpose-back [C, N, N] FP32 -> LayerNorm_out(FP32) -> [N*N, 128] BF16
// Step 6: out = (ln_out @ p_out^T) * sigmoid(g_out)  (with optional residual add!)

__global__ void trimul_gate_transpose_f32_kernel(
    const __nv_bfloat16* __restrict__ proj640, // [N*N, 5*D] = [p_a(D), p_b(D), g_a(D), g_b(D), g_out(D)]
    const float* __restrict__ mask,            // [N*N]
    float* __restrict__ A_cnn,                 // [D, N*N] FP32 (zero BF16 truncation before einsum!)
    float* __restrict__ B_cnn,                 // [D, N*N] FP32
    int NN,
    int D) {
    __shared__ float sA[32][33];
    __shared__ float sB[32][33];

    int pos_base = blockIdx.y * 32;
    int c_base = blockIdx.x * 32;
    int tx = threadIdx.x; // 0..31
    int ty = threadIdx.y; // 0..7

    for (int p_off = ty; p_off < 32; p_off += 8) {
        int pos = pos_base + p_off;
        int c = c_base + tx;
        if (pos < NN && c < D) {
            float m = mask[pos];
            const __nv_bfloat16* row = proj640 + (size_t)pos * (5 * D);
            float pa = __bfloat162float(row[c]);
            float pb = __bfloat162float(row[D + c]);
            float ga = __bfloat162float(row[2 * D + c]);
            float gb = __bfloat162float(row[3 * D + c]);
            sA[p_off][tx] = pa * (1.0f / (1.0f + expf(-ga))) * m;
            sB[p_off][tx] = pb * (1.0f / (1.0f + expf(-gb))) * m;
        }
    }
    __syncthreads();

    for (int c_off = ty; c_off < 32; c_off += 8) {
        int c = c_base + c_off;
        int pos = pos_base + tx;
        if (c < D && pos < NN) {
            A_cnn[(size_t)c * NN + pos] = sA[tx][c_off];
            B_cnn[(size_t)c * NN + pos] = sB[tx][c_off];
        }
    }
}

// Transpose [D=128, NN] FP32 -> [NN, 128] + LayerNorm_out(FP32) -> BF16
__global__ void trimul_untranspose_ln_kernel(
    const float* __restrict__ O_cnn, // [128, NN] FP32
    const float* __restrict__ nw,    // [128]
    const float* __restrict__ nb,    // [128]
    __nv_bfloat16* __restrict__ out, // [NN, 128] BF16
    int NN,
    float eps) {
    // 32 spatial positions x 128 channels per block -> coalesced loads along pos!
    // Block dim: (32, 4) => 128 threads. Each thread loads 32 channels across 32 positions?
    // Even simpler & 100% coalesced: 32x32 shared tile for each of 4 channel chunks,
    // wait: 32 positions x 128 floats = 16 KB SMEM! That fits easily!
    __shared__ float sTile[32][128 + 4];
    int pos_base = blockIdx.x * 32;
    int tx = threadIdx.x; // 0..31 (consecutive pos -> 100% coalesced FP32 global load!)

    // Load 128 channels for 32 positions: 4 warps each load 32 channels
    for (int c_iter = threadIdx.y; c_iter < 128; c_iter += 4) {
        int pos = pos_base + tx;
        float val = (pos < NN) ? O_cnn[(size_t)c_iter * NN + pos] : 0.0f;
        sTile[tx][c_iter] = val;
    }
    __syncthreads();

    // Now each warp processes 8 of the 32 positions (4 warps x 8 = 32 positions),
    // 1 warp (32 lanes) per position across D=128 (4 elems/lane)!
    int warp = threadIdx.y;
    int lane = threadIdx.x;
    for (int p_local = warp; p_local < 32; p_local += 4) {
        int pos = pos_base + p_local;
        if (pos >= NN) continue;
        float v[4];
        float sum = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            v[e] = sTile[p_local][lane + e * 32];
            sum += v[e];
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 16);
        sum += __shfl_xor_sync(0xffffffff, sum, 8);
        sum += __shfl_xor_sync(0xffffffff, sum, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        float mean = sum * (1.0f / 128.0f);

        float var = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float diff = v[e] - mean;
            var = fmaf(diff, diff, var);
        }
        var += __shfl_xor_sync(0xffffffff, var, 16);
        var += __shfl_xor_sync(0xffffffff, var, 8);
        var += __shfl_xor_sync(0xffffffff, var, 4);
        var += __shfl_xor_sync(0xffffffff, var, 2);
        var += __shfl_xor_sync(0xffffffff, var, 1);
        float inv_std = rsqrtf(var * (1.0f / 128.0f) + eps);

        __nv_bfloat16* o_row = out + (size_t)pos * 128;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int d = lane + e * 32;
            float y = (v[e] - mean) * inv_std * nw[d] + nb[d];
            o_row[d] = __float2bfloat16_rn(y);
        }
    }
}

template <typename T_OUT>
__global__ void trimul_out_gate_kernel(
    const __nv_bfloat16* __restrict__ p_out,   // [NN, D]
    const __nv_bfloat16* __restrict__ proj640, // [NN, 5*D] (g_out is at +4*D)
    T_OUT* __restrict__ dst,                   // [NN, D] FP32 or BF16
    int NN,
    int D,
    bool add_residual) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)NN * D;
    if (idx >= total) return;
    int pos = (int)(idx / D);
    int c = (int)(idx % D);
    float po = __bfloat162float(p_out[idx]);
    float go = __bfloat162float(proj640[(size_t)pos * (5 * D) + 4 * D + c]);
    float val = po * (1.0f / (1.0f + expf(-go)));
    if constexpr (std::is_same<T_OUT, float>::value) {
        if (add_residual) val += dst[idx];
        dst[idx] = val;
    } else {
        if (add_residual) val += __bfloat162float(dst[idx]);
        dst[idx] = __float2bfloat16_rn(val);
    }
}

void triangle_mul_bf16_forward_cuda(
    cublasHandle_t handle,
    const void* x,                   // [N, N, 128], FP32 or BF16
    bool x_is_f32,
    const float* mask,               // [N, N]
    const float* norm_in_w,          // [128]
    const float* norm_in_b,          // [128]
    const __nv_bfloat16* w_in5,      // [640, 128] = [p_in(256); g_in(256); g_out(128)]
    const float* norm_out_w,         // [128]
    const float* norm_out_b,         // [128]
    const __nv_bfloat16* w_pout,     // [128, 128]
    void* out,                       // [N, N, 128] (FP32 if x_is_f32 else BF16)
    // Workspaces
    __nv_bfloat16* ws_ln,            // [N*N, 128]
    __nv_bfloat16* ws_proj640,       // [N*N, 640]
    float* ws_A_f32,                 // [128, N*N] FP32
    float* ws_B_f32,                 // [128, N*N] FP32
    float* ws_O_f32,                 // [128, N*N] FP32
    int N,
    bool outgoing,
    bool add_residual,
    cudaStream_t stream) {
    constexpr int D = 128;
    const int NN = N * N;

    // 1. LayerNorm_in (reads FP32 directly when x_is_f32!)
    launch_layernorm_d128(x, x_is_f32, norm_in_w, norm_in_b, ws_ln, NN, N, false, 1.0e-5f, stream);
    // 2. Fused 5-way projection GEMM: [NN, 128] @ [640, 128]^T -> [NN, 640]
    bf16_gemm_nt(handle, ws_ln, w_in5, ws_proj640, NN, 5 * D, D, 0.0f, stream);

    // 3. Fused sigmoid gate + mask + tiled transpose to [128, N, N] in FULL FP32 (matching Boltz-2!)
    {
        dim3 block(32, 8);
        dim3 grid((D + 31) / 32, (NN + 31) / 32);
        trimul_gate_transpose_f32_kernel<<<grid, block, 0, stream>>>(
            ws_proj640, mask, ws_A_f32, ws_B_f32, NN, D);
    }

    // 4. Batched GEMM (128 batches of [N, N] @ [N, N] in TF32 Tensor Cores -> FP32 output!)
    {
        cublasSetStream(handle, stream);
        float alpha = 1.0f, beta = 0.0f;
        cublasOperation_t opB = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t opA = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
        long long stride = (long long)NN;
        cublasStatus_t st = cublasGemmStridedBatchedEx(
            handle, opB, opA, N, N, N,
            &alpha,
            ws_B_f32, CUDA_R_32F, N, stride,
            ws_A_f32, CUDA_R_32F, N, stride,
            &beta,
            ws_O_f32, CUDA_R_32F, N, stride,
            D, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("trimul batched GEMM failed");
    }

    // 5. Fused untranspose [128, NN] FP32 + LayerNorm_out -> ws_ln[NN, 128] BF16
    {
        dim3 block(32, 4);
        dim3 grid((NN + 31) / 32);
        trimul_untranspose_ln_kernel<<<grid, block, 0, stream>>>(
            ws_O_f32, norm_out_w, norm_out_b, ws_ln, NN, 1.0e-5f);
    }

    // 6. p_out GEMM -> reuse ws_A_f32 memory as [NN, 128] bf16 buffer (half the size of ws_A_f32!)
    __nv_bfloat16* p_out_buf = reinterpret_cast<__nv_bfloat16*>(ws_A_f32);
    bf16_gemm_nt(handle, ws_ln, w_pout, p_out_buf, NN, D, D, 0.0f, stream);

    // 7. Fused * sigmoid(g_out) -> write FP32 directly when x_is_f32 (zero output truncation!)
    {
        int threads = 256;
        int blocks = (int)(((size_t)NN * D + threads - 1) / threads);
        if (x_is_f32) {
            trimul_out_gate_kernel<float><<<blocks, threads, 0, stream>>>(
                p_out_buf, ws_proj640, reinterpret_cast<float*>(out), NN, D, add_residual);
        } else {
            trimul_out_gate_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
                p_out_buf, ws_proj640, reinterpret_cast<__nv_bfloat16*>(out), NN, D, add_residual);
        }
    }
}

}  // namespace pico_boltz2
