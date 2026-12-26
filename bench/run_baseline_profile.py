#!/usr/bin/env python3
"""
Deterministic Official Boltz-2 Baseline Runner & Fine-Grained Operator CUDA Profiler.

Instruments upstream `jwohlwend/boltz` (`Boltz2`) without altering a single mathematical
operation, recording:
  - Per-stage & per-operator CUDA event elapsed time (ms) and % of GPU wall time:
      * input_embedder
      * msa_module
      * pairformer.tri_mul_out / tri_mul_in / tri_att_start / tri_att_end / transition_z / seq_attn / transition_s
      * distogram_module
      * diffusion_conditioning
      * structure_module (200 denoising steps)
      * confidence_module
      * affinity_module
  - Peak GPU VRAM allocated & reserved (GiB)
  - Optional NVTX markers (`--nvtx`) for `nsys profile -t cuda,nvtx`
  - Optional layer-level reference tensor dump (`--dump-tensors`) for `bench/eval_parity.py`
  - Optional 200-step diffusion denoising trajectory frames (`--dump-trajectory`) for 3D folding visualization
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


def set_deterministic(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CudaOpProfiler:
    """Zero-overhead-when-disabled CUDA event + optional NVTX forward hook profiler."""

    def __init__(self, use_nvtx: bool = False) -> None:
        import torch

        self.torch = torch
        self.use_cuda = torch.cuda.is_available()
        self.use_nvtx = use_nvtx and self.use_cuda
        self.events: Dict[str, List[Tuple[Any, Any]]] = collections.defaultdict(list)
        self.cpu_times: Dict[str, List[float]] = collections.defaultdict(list)
        self.handles: List[Any] = []
        self._stack: Dict[int, Any] = {}

    def hook_module(self, label: str, module: Any) -> None:
        torch = self.torch

        def pre_hook(_mod: Any, _inp: Any) -> None:
            if self.use_nvtx:
                torch.cuda.nvtx.range_push(label)
            if self.use_cuda:
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                self._stack[id(_mod)] = ev_s
            else:
                self._stack[id(_mod)] = time.perf_counter()

        def post_hook(_mod: Any, _inp: Any, _out: Any) -> None:
            start = self._stack.pop(id(_mod), None)
            if self.use_cuda and start is not None:
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_e.record()
                self.events[label].append((start, ev_e))
            elif start is not None:
                self.cpu_times[label].append((time.perf_counter() - start) * 1e3)
            if self.use_nvtx:
                torch.cuda.nvtx.range_pop()

        self.handles.append(module.register_forward_pre_hook(pre_hook))
        self.handles.append(module.register_forward_hook(post_hook))

    def attach_boltz2(self, model: Any) -> None:
        top_modules = [
            ("input_embedder", getattr(model, "input_embedder", None)),
            ("msa_module", getattr(model, "msa_module", None)),
            ("template_module", getattr(model, "template_module", None)),
            ("pairformer_total", getattr(model, "pairformer_module", None)),
            ("distogram_module", getattr(model, "distogram_module", None)),
            ("diffusion_conditioning", getattr(model, "diffusion_conditioning", None)),
            ("structure_module_total", getattr(model, "structure_module", None)),
            ("confidence_module", getattr(model, "confidence_module", None)),
            ("affinity_module", getattr(model, "affinity_module", None)),
            ("affinity_module1", getattr(model, "affinity_module1", None)),
            ("affinity_module2", getattr(model, "affinity_module2", None)),
        ]
        for label, mod in top_modules:
            if mod is not None:
                self.hook_module(label, mod)

        # Fine-grained Pairformer sub-operator attribution
        pf = getattr(model, "pairformer_module", None)
        if pf is not None and hasattr(pf, "layers"):
            for layer in pf.layers:
                for sub_name, label in [
                    ("tri_mul_out", "pairformer.tri_mul_out"),
                    ("tri_mul_in", "pairformer.tri_mul_in"),
                    ("tri_att_start", "pairformer.tri_att_start"),
                    ("tri_att_end", "pairformer.tri_att_end"),
                    ("transition_z", "pairformer.transition_z"),
                    ("attention", "pairformer.seq_attention_pair_bias"),
                    ("transition_s", "pairformer.transition_s"),
                ]:
                    sub = getattr(layer, sub_name, None)
                    if sub is not None:
                        self.hook_module(label, sub)

    def summarize(self) -> Dict[str, Dict[str, float]]:
        if self.use_cuda:
            self.torch.cuda.synchronize()
        summary: Dict[str, Dict[str, float]] = {}
        if self.use_cuda:
            for label, pairs in self.events.items():
                ms_list = [s.elapsed_time(e) for s, e in pairs]
                summary[label] = {
                    "calls": len(ms_list),
                    "total_ms": round(sum(ms_list), 3),
                    "mean_ms": round(sum(ms_list) / max(len(ms_list), 1), 3),
                }
        else:
            for label, ms_list in self.cpu_times.items():
                summary[label] = {
                    "calls": len(ms_list),
                    "total_ms": round(sum(ms_list), 3),
                    "mean_ms": round(sum(ms_list) / max(len(ms_list), 1), 3),
                }
        return dict(sorted(summary.items(), key=lambda kv: -kv[1]["total_ms"]))

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def print_profile_table(summary: Dict[str, Dict[str, float]], wall_ms: float) -> None:
    print("\n=== Boltz-2 Fine-Grained Operator Profile ===")
    print(f"{'Operator':38s} | {'Calls':>6s} | {'Total (ms)':>11s} | {'Mean (ms)':>10s} | {'% Wall':>7s}")
    print("-" * 82)
    for op, stats in summary.items():
        pct = 100.0 * stats["total_ms"] / max(wall_ms, 1e-6)
        print(
            f"{op:38s} | {stats['calls']:6d} | {stats['total_ms']:11.2f} | "
            f"{stats['mean_ms']:10.3f} | {pct:6.1f}%"
        )
    print("-" * 82)
    print(f"Total End-to-End Inference Wall Time: {wall_ms / 1000.0:.3f} s ({wall_ms:.1f} ms)")


def run_boltz_cli_profiled(args: argparse.Namespace) -> int:
    try:
        import numpy as np
        import torch
        import boltz.main as boltz_main
        from boltz.model.models.boltz2 import Boltz2
    except ImportError as exc:
        print(
            f"[ERROR] Upstream `boltz` / `torch` not installed in this Python environment: {exc}\n"
            "Install on your target Blackwell GPU host (no proxy, mirror/direct):\n"
            "  pip install boltz\n"
            "Then re-run this script.",
            file=sys.stderr,
        )
        return 2

    set_deterministic(args.seed)
    profiler = CudaOpProfiler(use_nvtx=args.nvtx)
    captured_tensors: Dict[str, Any] = {}
    trajectory_frames: List[Any] = []

    orig_load = Boltz2.load_from_checkpoint

    def patched_load(*largs: Any, **lkwargs: Any) -> Any:
        model = orig_load(*largs, **lkwargs)
        profiler.attach_boltz2(model)

        if args.dump_tensors:
            orig_fwd = model.forward

            def wrapped_fwd(*fargs: Any, **fkwargs: Any) -> Any:
                out = orig_fwd(*fargs, **fkwargs)
                for k in ("s", "z", "pdistogram", "sample_atom_coords"):
                    if k in out and out[k] is not None:
                        captured_tensors[k] = out[k].detach().float().cpu().numpy()
                return out

            model.forward = wrapped_fwd

        if args.dump_trajectory and hasattr(model, "structure_module"):
            sm = model.structure_module
            if hasattr(sm, "score_model"):
                def traj_hook(_mod: Any, _inp: Any, out: Any) -> None:
                    # Capture predicted denoised coordinates every step (or every Nth step)
                    tensor = out[0] if isinstance(out, tuple) else out
                    if hasattr(tensor, "detach") and tensor.ndim >= 2 and tensor.shape[-1] == 3:
                        trajectory_frames.append(tensor[0].detach().float().cpu().numpy())

                profiler.handles.append(sm.score_model.register_forward_hook(traj_hook))

        return model

    Boltz2.load_from_checkpoint = classmethod(lambda cls, *a, **kw: patched_load(*a, **kw))

    case_name = os.path.splitext(os.path.basename(args.yaml))[0]
    case_out = os.path.join(args.out_dir, case_name)
    os.makedirs(case_out, exist_ok=True)

    cli_args = [
        args.yaml,
        "--out_dir",
        case_out,
        "--model",
        "boltz2",
        "--recycling_steps",
        str(args.recycling_steps),
        "--sampling_steps",
        str(args.sampling_steps),
        "--diffusion_samples",
        str(args.diffusion_samples),
        "--seed",
        str(args.seed),
        "--override",
    ]
    if args.use_msa_server:
        cli_args.append("--use_msa_server")
    if args.no_kernels:
        cli_args.append("--no_kernels")
    if args.accelerator:
        cli_args.extend(["--accelerator", args.accelerator])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        dev_name = torch.cuda.get_device_name(0)
        cc = torch.cuda.get_device_capability(0)
        total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    else:
        dev_name = "CPU"
        cc = (0, 0)
        total_vram_gib = 0.0

    t0 = time.perf_counter()
    try:
        boltz_main.predict.main(args=cli_args, standalone_mode=False)
    finally:
        wall_ms = (time.perf_counter() - t0) * 1e3
        summary = profiler.summarize()
        profiler.close()

    peak_alloc_gib = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    peak_res_gib = (
        torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0
    )

    if args.dump_tensors and captured_tensors:
        np.savez_compressed(os.path.join(case_out, "tensors.npz"), **captured_tensors)
    if args.dump_trajectory and trajectory_frames:
        np.savez_compressed(
            os.path.join(case_out, "diffusion_trajectory.npz"),
            frames=np.stack(trajectory_frames, axis=0),
        )

    profile_report = {
        "case": case_name,
        "yaml": args.yaml,
        "device": dev_name,
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "total_vram_gib": round(total_vram_gib, 2),
        "peak_vram_allocated_gib": round(peak_alloc_gib, 3),
        "peak_vram_reserved_gib": round(peak_res_gib, 3),
        "seed": args.seed,
        "recycling_steps": args.recycling_steps,
        "sampling_steps": args.sampling_steps,
        "diffusion_samples": args.diffusion_samples,
        "no_kernels": args.no_kernels,
        "wall_ms": round(wall_ms, 2),
        "operators": summary,
        "trajectory_frames_captured": len(trajectory_frames),
    }

    report_path = os.path.join(case_out, "profile_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(profile_report, f, indent=2)

    print_profile_table(summary, wall_ms)
    print(
        f"Device: {dev_name} (sm_{cc[0]}{cc[1]}) | "
        f"Peak VRAM alloc={peak_alloc_gib:.2f} GiB / reserved={peak_res_gib:.2f} GiB / total={total_vram_gib:.2f} GiB"
    )
    print(f"Saved profile report -> {report_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Official Boltz-2 Baseline & Operator Profiler")
    ap.add_argument("--yaml", required=True, help="Boltz-2 input YAML file")
    ap.add_argument("--out-dir", default="results/baseline", help="Output directory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--recycling-steps", type=int, default=3)
    ap.add_argument("--sampling-steps", type=int, default=200)
    ap.add_argument("--diffusion-samples", type=int, default=1)
    ap.add_argument("--use-msa-server", action="store_true", help="Use ColabFold MSA server (off by default)")
    ap.add_argument("--no-kernels", action="store_true", help="Disable cuEquivariance kernels (baseline comparison)")
    ap.add_argument("--accelerator", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--nvtx", action="store_true", help="Emit NVTX ranges for nsys profile")
    ap.add_argument("--dump-tensors", action="store_true", help="Save reference trunk/coords tensors.npz")
    ap.add_argument("--dump-trajectory", action="store_true", help="Capture intermediate 200-step denoising coordinates")
    args = ap.parse_args()
    return run_boltz_cli_profiled(args)


if __name__ == "__main__":
    sys.exit(main())
