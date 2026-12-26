#!/usr/bin/env python3
"""
Standalone Zero-Loss Unit & Speed Benchmark for pico-boltz2 Knife 1:
  1. BF16x6 Exact-FP32 Linear vs PyTorch IEEE FP32_PEDANTIC
  2. Fused Exact-FP32 Flash-Attention-with-Pair-Bias vs Official Boltz-2 AttentionPairBias
  3. Full 24-Layer PicoDiffusionTransformer (eager & CUDA-Graph) vs Official Boltz-2 DiffusionTransformer
"""

from __future__ import annotations

import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_metrics(name: str, ref: Any, cand: Any) -> None:
    import torch
    r = ref.detach().double()
    c = cand.detach().double()
    diff = c - r
    max_abs = float(diff.abs().max())
    rel_rms = float(diff.pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12))
    cos = float(torch.nn.functional.cosine_similarity(r.reshape(-1), c.reshape(-1), dim=0))
    print(f"  [{name}] max_abs={max_abs:.3e} | rel_rms={rel_rms:.3e} | cos_sim={cos:.9f}")
    assert torch.isfinite(cand).all(), f"{name}: non-finite values!"
    assert rel_rms < 5e-5, f"{name}: rel_rms too high ({rel_rms})"
    assert cos > 0.999999, f"{name}: cos_sim too low ({cos})"


def bench_ms(fn: Any, warmup: int = 3, iters: int = 10) -> float:
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main() -> int:
    import torch
    from boltz.model.modules.transformersv2 import DiffusionTransformer
    from pico_boltz2.kernels import bf16x6_linear_f32, pack_linear_weight_bf16x3
    from pico_boltz2.patch_boltz2 import PicoDiffusionTransformer

    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    device = torch.device("cuda")

    print("=== 1. Test Exact-FP32 BF16x6 Linear ===")
    lin = torch.nn.Linear(768, 3072, bias=True, device=device, dtype=torch.float32).eval()
    x = torch.randn(362, 768, device=device, dtype=torch.float32)
    brev = pack_linear_weight_bf16x3(lin.weight)
    with torch.no_grad():
        y_ref = lin(x)
        y_cand = bf16x6_linear_f32(x, brev, lin.bias)
    check_metrics("BF16x6 Linear (362x768->3072)", y_ref, y_cand)

    print("\n=== 2. Test Full 24-Layer DiffusionTransformer (Boltz-2 Exact Shape) ===")
    for BM, N, mult in [(1, 362, 1), (3, 256, 3), (3, 362, 3)]:
        print(f"\n--- Shape: BM={BM}, N={N}, mult={mult}, L=24, D=768, H=8 ---")
        torch.manual_seed(42)
        ref_mod = DiffusionTransformer(
            depth=24, heads=8, dim=768, dim_single_cond=768, pair_bias_attn=True
        ).to(device=device, dtype=torch.float32).eval()
        # Non-zero init for output_projection weights so gated residual path is thoroughly exercised!
        with torch.no_grad():
            for lyr in ref_mod.layers:
                lyr.output_projection[0].weight.normal_(0.0, 0.02)
                lyr.transition.output_projection[0].weight.normal_(0.0, 0.02)

        pico_eager = PicoDiffusionTransformer(ref_mod, use_cuda_graph=False).to(device).eval()
        pico_graph = PicoDiffusionTransformer(ref_mod, use_cuda_graph=True).to(device).eval()

        a = torch.randn(BM, N, 768, device=device, dtype=torch.float32)
        s = torch.randn(BM, N, 768, device=device, dtype=torch.float32)
        bias = torch.randn(BM // mult, N, N, 24 * 8, device=device, dtype=torch.float32) * 0.1
        mask = torch.ones(BM, N, device=device, dtype=torch.float32)
        mask[:, -5:] = 0.0  # test masked padding tokens too!

        with torch.no_grad():
            out_ref = ref_mod(a, s=s, bias=bias, mask=mask, multiplicity=mult)
            out_pe = pico_eager(a, s=s, bias=bias, mask=mask, multiplicity=mult)
            out_pg = pico_graph(a, s=s, bias=bias, mask=mask, multiplicity=mult)

        check_metrics("24L DiffusionTransformer (Pico Eager)", out_ref, out_pe)
        check_metrics("24L DiffusionTransformer (Pico CUDAGraph)", out_ref, out_pg)
        # Verify graph replay with DIFFERENT inputs updates correctly!
        a2 = torch.randn_like(a)
        s2 = torch.randn_like(s)
        with torch.no_grad():
            out_ref2 = ref_mod(a2, s=s2, bias=bias, mask=mask, multiplicity=mult)
            out_pg2 = pico_graph(a2, s=s2, bias=bias, mask=mask, multiplicity=mult)
        check_metrics("24L DiffusionTransformer (Graph Replay #2)", out_ref2, out_pg2)

        with torch.no_grad():
            t_ref = bench_ms(lambda: ref_mod(a, s=s, bias=bias, mask=mask, multiplicity=mult), warmup=2, iters=6)
            t_pe = bench_ms(lambda: pico_eager(a, s=s, bias=bias, mask=mask, multiplicity=mult), warmup=2, iters=6)
            t_pg = bench_ms(lambda: pico_graph(a, s=s, bias=bias, mask=mask, multiplicity=mult), warmup=2, iters=10)
        print(
            f"  [SPEED] Official FP32: {t_ref:.2f} ms | Pico Eager: {t_pe:.2f} ms ({t_ref/t_pe:.2f}x) | "
            f"Pico CUDAGraph: {t_pg:.2f} ms ({t_ref/t_pg:.2f}x)"
        )

    print("\nALL DIFFUSION PARITY & SPEED TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
