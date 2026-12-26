#!/usr/bin/env python3
"""Bit-exact parity and speedup verification for Knife 3A (Zero-Copy Fast Checkpoint Loader)."""

from __future__ import annotations

import os
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    import torch
    cache = os.environ.get("BOLTZ_CACHE", os.path.expanduser("~/.boltz"))
    ckpt_path = os.path.join(cache, "boltz2_conf.ckpt")
    if not os.path.exists(ckpt_path):
        print(f"[SKIP] {ckpt_path} not found (set BOLTZ_CACHE to run).")
        return 0

    from boltz.main import (
        Boltz2DiffusionParams,
        BoltzSteeringParams,
        MSAModuleArgs,
        PairformerArgsV2,
    )
    from boltz.model.models.boltz2 import Boltz2
    from pico_boltz2.fast_ckpt import fast_checkpoint_loading

    kw = dict(
        strict=True,
        map_location="cpu",
        diffusion_process_args=Boltz2DiffusionParams().__dict__,
        pairformer_args=PairformerArgsV2().__dict__,
        msa_args=MSAModuleArgs().__dict__,
        steering_args=BoltzSteeringParams().__dict__,
        ema=False,
        use_kernels=True,
    )

    t0 = time.perf_counter()
    m_orig = Boltz2.load_from_checkpoint(ckpt_path, **kw)
    t_orig = time.perf_counter() - t0

    t1 = time.perf_counter()
    with fast_checkpoint_loading():
        m_fast = Boltz2.load_from_checkpoint(ckpt_path, **kw)
    t_fast = time.perf_counter() - t1

    n_params = 0
    for (n1, p1), (n2, p2) in zip(m_orig.named_parameters(), m_fast.named_parameters()):
        assert n1 == n2, f"param name mismatch: {n1} vs {n2}"
        assert torch.equal(p1, p2), f"BIT MISMATCH in param {n1}"
        n_params += 1

    n_bufs = 0
    for (n1, b1), (n2, b2) in zip(m_orig.named_buffers(), m_fast.named_buffers()):
        assert n1 == n2, f"buffer name mismatch: {n1} vs {n2}"
        assert torch.equal(b1, b2), f"BIT MISMATCH in buffer {n1}"
        n_bufs += 1

    speedup = t_orig / max(t_fast, 1e-6)
    print(
        f"[PASS] fast_ckpt bit-exact across {n_params} params & {n_bufs} buffers (0 diffs) | "
        f"Official={t_orig:.2f}s -> Fast={t_fast:.2f}s ({speedup:.1f}x faster)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
