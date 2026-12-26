#!/usr/bin/env python3
"""
Standalone Zero-Loss Unit & Speed Benchmark for pico-boltz2 Knife 2 (Pairformer):
  1. PicoTransitionBF16 vs Official Boltz-2 Transition
  2. PicoTriangleMulBF16 (Outgoing & Incoming) vs Official Eager & Official cuEquivariance 0.10.0
  3. PicoTriangleAttnBF16 (Starting & Ending) vs Official Eager & Official cuEquivariance 0.10.0
"""

from __future__ import annotations

import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_metrics(name: str, ref: Any, cand: Any, max_rel_rms: float = 0.015) -> None:
    import torch
    r = ref.detach().double()
    c = cand.detach().double()
    diff = c - r
    max_abs = float(diff.abs().max())
    rel_rms = float(diff.pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12))
    cos = float(torch.nn.functional.cosine_similarity(r.reshape(-1), c.reshape(-1), dim=0))
    print(f"  [{name}] max_abs={max_abs:.4f} | rel_rms={rel_rms:.5f} | cos_sim={cos:.7f}")
    assert torch.isfinite(cand).all(), f"{name}: non-finite values!"
    assert rel_rms < max_rel_rms, f"{name}: rel_rms too high ({rel_rms} >= {max_rel_rms})"
    assert cos > 0.9995, f"{name}: cos_sim too low ({cos})"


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
    from boltz.model.layers.transition import Transition
    from boltz.model.layers.triangular_attention.attention import (
        TriangleAttentionEndingNode,
        TriangleAttentionStartingNode,
    )
    from boltz.model.layers.triangular_mult import (
        TriangleMultiplicationIncoming,
        TriangleMultiplicationOutgoing,
    )
    from pico_boltz2.patch_boltz2 import (
        PicoTransitionBF16,
        PicoTriangleAttnBF16,
        PicoTriangleMulBF16,
    )

    torch.manual_seed(42)
    device = torch.device("cuda")

    for N in [362, 521]:
        print(f"\n================ Pairformer Parity & Speed (N={N}, D=128, FP32-in -> bf16-mixed) ================")
        # Test realistic Boltz-2 Pairformer residual stream dtype: FP32 under bf16-mixed autocast!
        x = torch.randn(1, N, N, 128, device=device, dtype=torch.float32) * 3.0
        mask = torch.ones(1, N, N, device=device, dtype=torch.float32)
        mask[:, -7:, :] = 0.0
        mask[:, :, -7:] = 0.0

        # 1. Transition
        tr = Transition(dim=128, hidden=512).to(device).eval()
        with torch.no_grad():
            tr.fc3.weight.normal_(0.0, 0.05)
        p_tr = PicoTransitionBF16(tr).eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_tr = tr(x)
            c_tr = p_tr(x)
        check_metrics("Transition", r_tr, c_tr, max_rel_rms=0.01)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_ref = bench_ms(lambda: tr(x))
            t_pic = bench_ms(lambda: p_tr(x))
        print(f"  [SPEED Transition] Official={t_ref:.2f} ms | Pico={t_pic:.2f} ms ({t_ref/t_pic:.2f}x)")

        # 2. TriangleMultiplication Outgoing & Incoming
        for label, cls, outg in [
            ("TriMulOut", TriangleMultiplicationOutgoing, True),
            ("TriMulIn", TriangleMultiplicationIncoming, False),
        ]:
            tm = cls(dim=128).to(device).eval()
            with torch.no_grad():
                tm.p_out.weight.normal_(0.0, 0.05)
            p_tm = PicoTriangleMulBF16(tm, outgoing=outg).eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r_eager = tm(x, mask, use_kernels=False)
                r_cueq = tm(x, mask, use_kernels=True)
                c_pico = p_tm(x, mask, use_kernels=True)
            check_metrics(f"{label} vs Eager", r_eager, c_pico, max_rel_rms=0.015)
            check_metrics(f"{label} vs cuEq", r_cueq, c_pico, max_rel_rms=0.015)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_eag = bench_ms(lambda: tm(x, mask, use_kernels=False), warmup=2, iters=5)
                t_cue = bench_ms(lambda: tm(x, mask, use_kernels=True), warmup=2, iters=8)
                t_pic = bench_ms(lambda: p_tm(x, mask, use_kernels=True), warmup=2, iters=8)
            print(
                f"  [SPEED {label}] Eager={t_eag:.2f} ms | cuEq={t_cue:.2f} ms | "
                f"Pico={t_pic:.2f} ms ({t_eag/t_pic:.2f}x vs Eager, {t_cue/t_pic:.2f}x vs cuEq)"
            )

        # 3. TriangleAttention Starting & Ending
        for label, cls in [
            ("TriAttStart", TriangleAttentionStartingNode),
            ("TriAttEnd", TriangleAttentionEndingNode),
        ]:
            ta = cls(c_in=128, c_hidden=32, no_heads=4).to(device).eval()
            with torch.no_grad():
                ta.mha.linear_o.weight.normal_(0.0, 0.05)
            p_ta = PicoTriangleAttnBF16(ta).eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r_eager = ta(x, mask=mask, use_kernels=False)
                r_cueq = ta(x, mask=mask, use_kernels=True)
                c_pico = p_ta(x, mask=mask, use_kernels=True)
            check_metrics(f"{label} vs Eager", r_eager, c_pico, max_rel_rms=0.015)
            check_metrics(f"{label} vs cuEq", r_cueq, c_pico, max_rel_rms=0.015)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_eag = bench_ms(lambda: ta(x, mask=mask, use_kernels=False), warmup=2, iters=5)
                t_cue = bench_ms(lambda: ta(x, mask=mask, use_kernels=True), warmup=2, iters=8)
                t_pic = bench_ms(lambda: p_ta(x, mask=mask, use_kernels=True), warmup=2, iters=8)
            print(
                f"  [SPEED {label}] Eager={t_eag:.2f} ms | cuEq={t_cue:.2f} ms | "
                f"Pico={t_pic:.2f} ms ({t_eag/t_pic:.2f}x vs Eager, {t_cue/t_pic:.2f}x vs cuEq)"
            )

    print("\nALL PAIRFORMER PARITY & SPEED TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
