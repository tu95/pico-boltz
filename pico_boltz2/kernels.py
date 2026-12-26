"""ctypes binding to libpico_boltz2.so (Zero PyTorch C++ ABI dependency, CUDA-Graph safe)."""

from __future__ import annotations

import ctypes
import os
from typing import List, Optional

import torch

_LIB: Optional[ctypes.CDLL] = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    here = os.path.dirname(os.path.abspath(__file__))
    lib_path = os.path.join(here, "libpico_boltz2.so")
    if not os.path.exists(lib_path):
        raise FileNotFoundError(
            f"{lib_path} not found. Run `bash csrc/build.sh` on your CUDA host first."
        )
    lib = ctypes.CDLL(lib_path)

    lib.pico_boltz2_init.argtypes = []
    lib.pico_boltz2_init.restype = ctypes.c_int

    lib.pico_boltz2_pack_linear_weight.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.pico_boltz2_pack_linear_weight.restype = ctypes.c_int

    lib.pico_boltz2_bf16x6_linear.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.pico_boltz2_bf16x6_linear.restype = ctypes.c_int

    lib.pico_boltz2_flash_attn_pair_bias.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.pico_boltz2_flash_attn_pair_bias.restype = ctypes.c_int

    lib.pico_boltz2_diffusion_transformer_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.pico_boltz2_diffusion_transformer_forward.restype = ctypes.c_int

    lib.pico_boltz2_transition_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.pico_boltz2_transition_bf16.restype = ctypes.c_int

    lib.pico_boltz2_triangle_mul_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.pico_boltz2_triangle_mul_bf16.restype = ctypes.c_int

    lib.pico_boltz2_triangle_attn_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ]
    lib.pico_boltz2_triangle_attn_bf16.restype = ctypes.c_int

    rc = lib.pico_boltz2_init()
    if rc != 0:
        raise RuntimeError(f"pico_boltz2_init failed with rc={rc}")
    _LIB = lib
    return lib


def pack_linear_weight_bf16x3(weight_nk: torch.Tensor) -> torch.Tensor:
    """Pack FP32 weight [N, K] into BF16x3 reverse-slice layout [3*K, N] on CUDA."""
    w = weight_nk.detach().float().contiguous()
    assert w.is_cuda and w.ndim == 2
    N, K = w.shape
    out = torch.empty((3 * K, N), device=w.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(w.device).cuda_stream
    rc = get_lib().pico_boltz2_pack_linear_weight(
        w.data_ptr(), out.data_ptr(), N, K, stream
    )
    if rc != 0:
        raise RuntimeError(f"pico_boltz2_pack_linear_weight failed: rc={rc}")
    return out


class _WorkspacePool:
    """Reusable per-device workspace buffers to eliminate allocations in hot paths."""

    def __init__(self) -> None:
        self.act3: Optional[torch.Tensor] = None
        self.og_all: Optional[torch.Tensor] = None
        self.tmp: Optional[torch.Tensor] = None
        self.pf_bf16_a: Optional[torch.Tensor] = None
        self.pf_bf16_b: Optional[torch.Tensor] = None
        self.pf_bf16_c: Optional[torch.Tensor] = None
        self.pf_bf16_d: Optional[torch.Tensor] = None
        self.pf_f32: Optional[torch.Tensor] = None
        self.pf_f32_a: Optional[torch.Tensor] = None
        self.pf_f32_b: Optional[torch.Tensor] = None

    def _get_buf(self, attr: str, n_elems: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        buf = getattr(self, attr)
        if buf is None or buf.device != device or buf.dtype != dtype or buf.numel() < n_elems:
            buf = torch.empty(n_elems, device=device, dtype=dtype)
            setattr(self, attr, buf)
        return buf

    def get_act3(self, n_elems: int, device: torch.device) -> torch.Tensor:
        if self.act3 is None or self.act3.device != device or self.act3.numel() < n_elems:
            self.act3 = torch.empty(n_elems, device=device, dtype=torch.bfloat16)
        return self.act3

    def get_og_all(self, n_elems: int, device: torch.device) -> torch.Tensor:
        if self.og_all is None or self.og_all.device != device or self.og_all.numel() < n_elems:
            self.og_all = torch.empty(n_elems, device=device, dtype=torch.float32)
        return self.og_all

    def get_tmp(self, n_elems: int, device: torch.device) -> torch.Tensor:
        if self.tmp is None or self.tmp.device != device or self.tmp.numel() < n_elems:
            self.tmp = torch.empty(n_elems, device=device, dtype=torch.float32)
        return self.tmp

    def clear_pairformer(self) -> None:
        self.pf_bf16_a = None
        self.pf_bf16_b = None
        self.pf_bf16_c = None
        self.pf_bf16_d = None
        self.pf_f32 = None
        self.pf_f32_a = None
        self.pf_f32_b = None

    def clear_diffusion(self) -> None:
        self.act3 = None
        self.og_all = None
        self.tmp = None


_WS = _WorkspacePool()


def bf16x6_linear_f32(
    x: torch.Tensor,
    brev_3kn: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact 24-bit IEEE FP32 Linear via 3-GEMM BF16x6 Tensor Cores."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = brev_3kn.shape[1]
    assert brev_3kn.shape[0] == 3 * K and (K % 4 == 0)
    x2d = x.contiguous().view(-1, K)
    M = x2d.shape[0]
    y2d = torch.empty((M, N), device=x.device, dtype=torch.float32)
    ws_a3 = _WS.get_act3(M * 3 * K, x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    bias_ptr = bias.data_ptr() if bias is not None else 0
    rc = get_lib().pico_boltz2_bf16x6_linear(
        x2d.data_ptr(),
        brev_3kn.data_ptr(),
        bias_ptr,
        y2d.data_ptr(),
        ws_a3.data_ptr(),
        M,
        N,
        K,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"pico_boltz2_bf16x6_linear failed: rc={rc}")
    return y2d.view(*orig_shape[:-1], N)


def diffusion_transformer_forward(
    a: torch.Tensor,
    s: torch.Tensor,
    pair_bias_lbhnn: torch.Tensor,
    mask: torch.Tensor,
    all_og_w3: torch.Tensor,
    layer_ptrs_arr: ctypes.Array,
    L: int,
    H: int,
    H_inner: int,
    mult: int,
) -> torch.Tensor:
    """Run all L layers of Boltz-2 DiffusionTransformer in a single C++/CUDA call."""
    BM, N, D = a.shape
    M = BM * N
    a_out = a.float().contiguous().clone()
    s_c = s.float().contiguous()
    m_c = mask.float().contiguous()
    ws_act3 = _WS.get_act3(M * 3 * max(D, H_inner), a.device)
    ws_og = _WS.get_og_all(M * 2 * L * D, a.device)
    ws_tmp = _WS.get_tmp(M * max(4 * D, 3 * H_inner), a.device)
    stream = torch.cuda.current_stream(a.device).cuda_stream

    rc = get_lib().pico_boltz2_diffusion_transformer_forward(
        a_out.data_ptr(),
        s_c.data_ptr(),
        pair_bias_lbhnn.data_ptr(),
        m_c.data_ptr(),
        all_og_w3.data_ptr(),
        layer_ptrs_arr,
        L,
        BM,
        N,
        D,
        H,
        H_inner,
        mult,
        ws_act3.data_ptr(),
        ws_og.data_ptr(),
        ws_tmp.data_ptr(),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"pico_boltz2_diffusion_transformer_forward failed: rc={rc}")
    return a_out


def transition_bf16_forward(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    w12: torch.Tensor,
    w3: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    add_residual: bool = False,
) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    H = w3.shape[1]
    if x.dtype == torch.float32:
        x_in = x.contiguous()
        x_is_f32 = 1
    else:
        x_in = x.to(dtype=torch.bfloat16).contiguous()
        x_is_f32 = 0
    M = x_in.numel() // D
    if out is None:
        out_t = torch.empty(orig_shape, device=x.device, dtype=torch.bfloat16)
        add_residual = False
    else:
        out_t = out
    ws_ln = _WS._get_buf("pf_bf16_a", M * D, x.device, torch.bfloat16)
    ws_2h = _WS._get_buf("pf_bf16_b", M * 2 * H, x.device, torch.bfloat16)
    ws_h = _WS._get_buf("pf_bf16_c", M * H, x.device, torch.bfloat16)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = get_lib().pico_boltz2_transition_bf16(
        x_in.data_ptr(), x_is_f32, norm_w.data_ptr(), norm_b.data_ptr(),
        w12.data_ptr(), w3.data_ptr(), out_t.data_ptr(),
        ws_ln.data_ptr(), ws_2h.data_ptr(), ws_h.data_ptr(),
        M, D, H, 1 if add_residual else 0, stream,
    )
    if rc != 0:
        raise RuntimeError(f"pico_boltz2_transition_bf16 failed: rc={rc}")
    return out_t.view(orig_shape)


def triangle_mul_bf16_forward(
    x: torch.Tensor,
    mask: torch.Tensor,
    norm_in_w: torch.Tensor,
    norm_in_b: torch.Tensor,
    w_in5: torch.Tensor,
    norm_out_w: torch.Tensor,
    norm_out_b: torch.Tensor,
    w_pout: torch.Tensor,
    outgoing: bool,
    out: Optional[torch.Tensor] = None,
    add_residual: bool = False,
) -> torch.Tensor:
    B, N, N2, D = x.shape
    assert N == N2 and D == 128
    if x.dtype == torch.float32:
        x_in = x.contiguous()
        x_is_f32 = 1
    else:
        x_in = x.to(dtype=torch.bfloat16).contiguous()
        x_is_f32 = 0
    m_f32 = mask.float().contiguous()
    if out is None:
        out_t = torch.empty(
            (B, N, N, D),
            device=x.device,
            dtype=torch.float32 if x_is_f32 else torch.bfloat16,
        )
        add_residual = False
    else:
        out_t = out
    NN = N * N
    ws_ln = _WS._get_buf("pf_bf16_a", NN * D, x.device, torch.bfloat16)
    ws_proj640 = _WS._get_buf("pf_bf16_b", NN * 5 * D, x.device, torch.bfloat16)
    ws_A = _WS._get_buf("pf_f32_a", NN * D, x.device, torch.float32)
    ws_B = _WS._get_buf("pf_f32_b", NN * D, x.device, torch.float32)
    ws_O = _WS._get_buf("pf_f32", NN * D, x.device, torch.float32)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    lib = get_lib()
    for b in range(B):
        rc = lib.pico_boltz2_triangle_mul_bf16(
            x_in[b].data_ptr(), x_is_f32, m_f32[b].data_ptr(),
            norm_in_w.data_ptr(), norm_in_b.data_ptr(), w_in5.data_ptr(),
            norm_out_w.data_ptr(), norm_out_b.data_ptr(), w_pout.data_ptr(),
            out_t[b].data_ptr(),
            ws_ln.data_ptr(), ws_proj640.data_ptr(), ws_A.data_ptr(), ws_B.data_ptr(), ws_O.data_ptr(),
            N, 1 if outgoing else 0, 1 if add_residual else 0, stream,
        )
        if rc != 0:
            raise RuntimeError(f"pico_boltz2_triangle_mul_bf16 failed: rc={rc}")
    return out_t


def triangle_attn_bf16_forward(
    x: torch.Tensor,
    mask: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    w_qkvgb: torch.Tensor,
    w_o: torch.Tensor,
    starting: bool,
    out: Optional[torch.Tensor] = None,
    add_residual: bool = False,
) -> torch.Tensor:
    B, N, N2, D = x.shape
    assert N == N2 and D == 128
    if x.dtype == torch.float32:
        x_in = x.contiguous()
        x_is_f32 = 1
    else:
        x_in = x.to(dtype=torch.bfloat16).contiguous()
        x_is_f32 = 0
    m_f32 = mask.float().contiguous()
    if out is None:
        out_t = torch.empty((B, N, N, D), device=x.device, dtype=torch.bfloat16)
        add_residual = False
    else:
        out_t = out
    NN = N * N
    ws_ln = _WS._get_buf("pf_bf16_a", NN * D, x.device, torch.bfloat16)
    ws_qkvgb = _WS._get_buf("pf_bf16_b", NN * 516, x.device, torch.bfloat16)
    ws_bias = _WS._get_buf("pf_bf16_c", 4 * NN, x.device, torch.bfloat16)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    lib = get_lib()
    for b in range(B):
        rc = lib.pico_boltz2_triangle_attn_bf16(
            x_in[b].data_ptr(), x_is_f32, m_f32[b].data_ptr(),
            ln_w.data_ptr(), ln_b.data_ptr(), w_qkvgb.data_ptr(), w_o.data_ptr(),
            out_t[b].data_ptr(),
            ws_ln.data_ptr(), ws_qkvgb.data_ptr(), ws_bias.data_ptr(),
            N, 1 if starting else 0, 1 if add_residual else 0, stream,
        )
        if rc != 0:
            raise RuntimeError(f"pico_boltz2_triangle_attn_bf16 failed: rc={rc}")
    return out_t
