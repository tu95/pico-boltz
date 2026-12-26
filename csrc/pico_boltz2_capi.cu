/*
 * pico-boltz2: Stable C ABI for Zero-Loss Blackwell CUDA Kernels (Zero PyTorch C++ ABI Lock-in).
 * License: MIT
 */

#include "bf16x6_gemm.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace pico_boltz2 {

struct LayerWeights {
    const float* adaln1_s_norm_w;
    const __nv_bfloat16* adaln1_sb_w3;
    const float* adaln1_scale_b;
    const __nv_bfloat16* qkvg_w3;
    const float* q_b;
    const __nv_bfloat16* proj_o_w3;
    const float* og1_b;
    const float* adaln2_s_norm_w;
    const __nv_bfloat16* adaln2_sb_w3;
    const float* adaln2_scale_b;
    const __nv_bfloat16* swish_a2b_w3;
    const __nv_bfloat16* b2a_w3;
    const float* og2_b;
};

void diffusion_transformer_forward_cuda(
    cublasHandle_t handle,
    float* d_a,
    const float* d_s,
    const float* d_pair_bias,
    const float* d_mask,
    const __nv_bfloat16* d_all_og_w3,
    const LayerWeights* layers,
    int L,
    int BM,
    int N,
    int D,
    int H,
    int H_inner,
    int mult,
    __nv_bfloat16* ws_act3,
    float* ws_og_all,
    float* ws_tmp,
    cudaStream_t stream);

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
    cudaStream_t stream);

void transition_bf16_forward_cuda(
    cublasHandle_t handle,
    const void* x,
    bool x_is_f32,
    const float* norm_w,
    const float* norm_b,
    const __nv_bfloat16* w12,
    const __nv_bfloat16* w3,
    __nv_bfloat16* out,
    __nv_bfloat16* ws_ln,
    __nv_bfloat16* ws_2h,
    __nv_bfloat16* ws_h,
    int M,
    int D,
    int H,
    bool add_residual,
    cudaStream_t stream);

void triangle_mul_bf16_forward_cuda(
    cublasHandle_t handle,
    const void* x,
    bool x_is_f32,
    const float* mask,
    const float* norm_in_w,
    const float* norm_in_b,
    const __nv_bfloat16* w_in5,
    const float* norm_out_w,
    const float* norm_out_b,
    const __nv_bfloat16* w_pout,
    void* out,
    __nv_bfloat16* ws_ln,
    __nv_bfloat16* ws_proj640,
    float* ws_A_f32,
    float* ws_B_f32,
    float* ws_O_f32,
    int N,
    bool outgoing,
    bool add_residual,
    cudaStream_t stream);

void triangle_attn_bf16_forward_cuda(
    cublasHandle_t handle,
    const void* x,
    bool x_is_f32,
    const float* mask,
    const float* ln_w,
    const float* ln_b,
    const __nv_bfloat16* w_qkvgb,
    const __nv_bfloat16* w_o,
    __nv_bfloat16* out,
    __nv_bfloat16* ws_ln,
    __nv_bfloat16* ws_qkvgb,
    __nv_bfloat16* ws_bias,
    int N,
    bool starting,
    bool add_residual,
    cudaStream_t stream);

__global__ void add_bias_1d_kernel(float* __restrict__ y, const float* __restrict__ bias, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx >= total) return;
    y[idx] += bias[idx % N];
}

static cublasHandle_t g_cublas = nullptr;

static cublasHandle_t get_cublas() {
    if (!g_cublas) {
        cublasStatus_t st = cublasCreate(&g_cublas);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[pico-boltz2] cublasCreate failed: %d\n", (int)st);
            return nullptr;
        }
    }
    return g_cublas;
}

}  // namespace pico_boltz2

extern "C" {

int pico_boltz2_init() {
    return pico_boltz2::get_cublas() ? 0 : -1;
}

int pico_boltz2_pack_linear_weight(
    const float* W_NK,
    void* Brev_3KN,
    int N,
    int K,
    uint64_t stream_u64) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    pico_boltz2::launch_pack_linear_weight_bf16x3(
        W_NK, reinterpret_cast<__nv_bfloat16*>(Brev_3KN), N, K, stream);
    return (int)cudaGetLastError();
}

int pico_boltz2_bf16x6_linear(
    const float* X_MK,
    const void* Brev_3KN,
    const float* bias_N,     // nullable
    float* Y_MN,
    void* ws_A3_M3K,         // workspace [M, 3*K] bf16
    int M,
    int N,
    int K,
    uint64_t stream_u64) {
    auto handle = pico_boltz2::get_cublas();
    if (!handle) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    auto* A3 = reinterpret_cast<__nv_bfloat16*>(ws_A3_M3K);
    auto* Brev = reinterpret_cast<const __nv_bfloat16*>(Brev_3KN);

    pico_boltz2::launch_split_act_fp32_to_bf16x3(X_MK, A3, M, K, stream);
    try {
        pico_boltz2::bf16x6_gemm_prepacked(handle, A3, Brev, Y_MN, M, N, K, stream);
    } catch (const std::exception& e) {
        fprintf(stderr, "[pico-boltz2] %s\n", e.what());
        return -2;
    }
    if (bias_N != nullptr) {
        size_t total = (size_t)M * N;
        int threads = 256;
        int blocks = (int)((total + threads - 1) / threads);
        pico_boltz2::add_bias_1d_kernel<<<blocks, threads, 0, stream>>>(Y_MN, bias_N, M, N);
    }
    return (int)cudaGetLastError();
}

int pico_boltz2_flash_attn_pair_bias(
    const float* qkvg,
    const float* q_bias,
    const float* pair_bias,
    const float* mask,
    void* out3_bf16,
    float* out_fp32,
    int BM,
    int N,
    int H,
    int D,
    int mult,
    uint64_t stream_u64) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    pico_boltz2::launch_flash_attn_pair_bias_fp32(
        qkvg, q_bias, pair_bias, mask,
        reinterpret_cast<__nv_bfloat16*>(out3_bf16),
        out_fp32, BM, N, H, D, mult, stream);
    return (int)cudaGetLastError();
}

// Flat pointer table per layer: 13 uint64_t device pointers per layer (total 13 * L)
int pico_boltz2_diffusion_transformer_forward(
    float* d_a,
    const float* d_s,
    const float* d_pair_bias,
    const float* d_mask,
    const void* d_all_og_w3,
    const uint64_t* layer_ptrs_host,
    int L,
    int BM,
    int N,
    int D,
    int H,
    int H_inner,
    int mult,
    void* ws_act3,
    float* ws_og_all,
    float* ws_tmp,
    uint64_t stream_u64) {
    auto handle = pico_boltz2::get_cublas();
    if (!handle) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);

    std::vector<pico_boltz2::LayerWeights> layers(L);
    for (int l = 0; l < L; ++l) {
        const uint64_t* p = layer_ptrs_host + l * 13;
        layers[l].adaln1_s_norm_w = reinterpret_cast<const float*>(p[0]);
        layers[l].adaln1_sb_w3    = reinterpret_cast<const __nv_bfloat16*>(p[1]);
        layers[l].adaln1_scale_b  = reinterpret_cast<const float*>(p[2]);
        layers[l].qkvg_w3         = reinterpret_cast<const __nv_bfloat16*>(p[3]);
        layers[l].q_b             = reinterpret_cast<const float*>(p[4]);
        layers[l].proj_o_w3       = reinterpret_cast<const __nv_bfloat16*>(p[5]);
        layers[l].og1_b           = reinterpret_cast<const float*>(p[6]);
        layers[l].adaln2_s_norm_w = reinterpret_cast<const float*>(p[7]);
        layers[l].adaln2_sb_w3    = reinterpret_cast<const __nv_bfloat16*>(p[8]);
        layers[l].adaln2_scale_b  = reinterpret_cast<const float*>(p[9]);
        layers[l].swish_a2b_w3    = reinterpret_cast<const __nv_bfloat16*>(p[10]);
        layers[l].b2a_w3          = reinterpret_cast<const __nv_bfloat16*>(p[11]);
        layers[l].og2_b           = reinterpret_cast<const float*>(p[12]);
    }

    try {
        pico_boltz2::diffusion_transformer_forward_cuda(
            handle, d_a, d_s, d_pair_bias, d_mask,
            reinterpret_cast<const __nv_bfloat16*>(d_all_og_w3),
            layers.data(), L, BM, N, D, H, H_inner, mult,
            reinterpret_cast<__nv_bfloat16*>(ws_act3),
            ws_og_all, ws_tmp, stream);
    } catch (const std::exception& e) {
        fprintf(stderr, "[pico-boltz2] %s\n", e.what());
        return -2;
    }
    return (int)cudaGetLastError();
}

int pico_boltz2_transition_bf16(
    const void* x,
    int x_is_f32,
    const float* norm_w,
    const float* norm_b,
    const void* w12,
    const void* w3,
    void* out,
    void* ws_ln,
    void* ws_2h,
    void* ws_h,
    int M,
    int D,
    int H,
    int add_residual,
    uint64_t stream_u64) {
    auto handle = pico_boltz2::get_cublas();
    if (!handle) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    try {
        pico_boltz2::transition_bf16_forward_cuda(
            handle,
            x, x_is_f32 != 0,
            norm_w, norm_b,
            reinterpret_cast<const __nv_bfloat16*>(w12),
            reinterpret_cast<const __nv_bfloat16*>(w3),
            reinterpret_cast<__nv_bfloat16*>(out),
            reinterpret_cast<__nv_bfloat16*>(ws_ln),
            reinterpret_cast<__nv_bfloat16*>(ws_2h),
            reinterpret_cast<__nv_bfloat16*>(ws_h),
            M, D, H, add_residual != 0, stream);
    } catch (const std::exception& e) {
        fprintf(stderr, "[pico-boltz2] %s\n", e.what());
        return -2;
    }
    return (int)cudaGetLastError();
}

int pico_boltz2_triangle_mul_bf16(
    const void* x,
    int x_is_f32,
    const float* mask,
    const float* norm_in_w,
    const float* norm_in_b,
    const void* w_in5,
    const float* norm_out_w,
    const float* norm_out_b,
    const void* w_pout,
    void* out,
    void* ws_ln,
    void* ws_proj640,
    void* ws_A,
    void* ws_B,
    float* ws_O_f32,
    int N,
    int outgoing,
    int add_residual,
    uint64_t stream_u64) {
    auto handle = pico_boltz2::get_cublas();
    if (!handle) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    try {
        pico_boltz2::triangle_mul_bf16_forward_cuda(
            handle,
            x, x_is_f32 != 0,
            mask, norm_in_w, norm_in_b,
            reinterpret_cast<const __nv_bfloat16*>(w_in5),
            norm_out_w, norm_out_b,
            reinterpret_cast<const __nv_bfloat16*>(w_pout),
            out,
            reinterpret_cast<__nv_bfloat16*>(ws_ln),
            reinterpret_cast<__nv_bfloat16*>(ws_proj640),
            reinterpret_cast<float*>(ws_A),
            reinterpret_cast<float*>(ws_B),
            ws_O_f32,
            N, outgoing != 0, add_residual != 0, stream);
    } catch (const std::exception& e) {
        fprintf(stderr, "[pico-boltz2] %s\n", e.what());
        return -2;
    }
    return (int)cudaGetLastError();
}

int pico_boltz2_triangle_attn_bf16(
    const void* x,
    int x_is_f32,
    const float* mask,
    const float* ln_w,
    const float* ln_b,
    const void* w_qkvgb,
    const void* w_o,
    void* out,
    void* ws_ln,
    void* ws_qkvgb,
    void* ws_bias,
    int N,
    int starting,
    int add_residual,
    uint64_t stream_u64) {
    auto handle = pico_boltz2::get_cublas();
    if (!handle) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    try {
        pico_boltz2::triangle_attn_bf16_forward_cuda(
            handle,
            x, x_is_f32 != 0,
            mask, ln_w, ln_b,
            reinterpret_cast<const __nv_bfloat16*>(w_qkvgb),
            reinterpret_cast<const __nv_bfloat16*>(w_o),
            reinterpret_cast<__nv_bfloat16*>(out),
            reinterpret_cast<__nv_bfloat16*>(ws_ln),
            reinterpret_cast<__nv_bfloat16*>(ws_qkvgb),
            reinterpret_cast<__nv_bfloat16*>(ws_bias),
            N, starting != 0, add_residual != 0, stream);
    } catch (const std::exception& e) {
        fprintf(stderr, "[pico-boltz2] %s\n", e.what());
        return -2;
    }
    return (int)cudaGetLastError();
}

}  // extern "C"
