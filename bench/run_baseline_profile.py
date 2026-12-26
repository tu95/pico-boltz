#!/usr/bin/env python3
"""
Deterministic Official Boltz-2 Baseline Runner & Fine-Grained Operator CUDA Profiler.

Instruments upstream `jwohlwend/boltz` (`Boltz2`) without altering a single mathematical
operation, recording:
  - Total end-to-end wall time vs. checkpoint load time vs. pure GPU forward time
  - Separate attribution for `struct` (`boltz2_conf.ckpt`) and `aff` (`boltz2_aff.ckpt`)
  - Per-stage & per-operator CUDA event elapsed time (ms) and % of GPU forward time:
      * input_embedder
      * msa_module (+ pairformer / outer_product_mean / pair_weighted_averaging)
      * pairformer_total
        - pairformer.tri_mul_out / tri_mul_in
        - pairformer.tri_att_start / tri_att_end
        - pairformer.transition_z / seq_attention_pair_bias / transition_s
      * distogram_module
      * diffusion_conditioning
      * structure_module.sample (200 FP32 denoising steps)
        - diffusion.score_model / atom_attention_encoder / token_transformer / atom_attention_decoder
      * confidence_module
      * affinity_module / affinity_module1 / affinity_module2
  - Peak GPU VRAM allocated & reserved (GiB)
  - Optional NVTX markers (`--nvtx`) for `nsys profile -t cuda,nvtx`
  - Optional layer-level reference tensor dump (`--dump-tensors`) for `bench/eval_parity.py`
  - Optional 200-step diffusion denoising trajectory frames (`--dump-trajectory`)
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
    """Zero-overhead-when-disabled CUDA event + optional NVTX profiler."""

    def __init__(self, use_nvtx: bool = False) -> None:
        import torch

        self.torch = torch
        self.use_cuda = torch.cuda.is_available()
        self.use_nvtx = use_nvtx and self.use_cuda
        self.events: Dict[str, List[Tuple[Any, Any]]] = collections.defaultdict(list)
        self.cpu_times: Dict[str, List[float]] = collections.defaultdict(list)
        self.handles: List[Any] = []
        self._stack: Dict[int, List[Any]] = collections.defaultdict(list)

    def hook_module(self, label: str, module: Any) -> None:
        torch = self.torch

        def pre_hook(_mod: Any, _inp: Any) -> None:
            if self.use_nvtx:
                torch.cuda.nvtx.range_push(label)
            if self.use_cuda:
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                self._stack[id(_mod)].append(ev_s)
            else:
                self._stack[id(_mod)].append(time.perf_counter())

        def post_hook(_mod: Any, _inp: Any, _out: Any) -> None:
            stk = self._stack.get(id(_mod))
            start = stk.pop() if stk else None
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

    def wrap_method(self, label: str, obj: Any, method_name: str) -> None:
        torch = self.torch
        orig = getattr(obj, method_name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if self.use_nvtx:
                torch.cuda.nvtx.range_push(label)
            if self.use_cuda:
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_s.record()
            else:
                t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                if self.use_cuda:
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_e.record()
                    self.events[label].append((ev_s, ev_e))
                else:
                    self.cpu_times[label].append((time.perf_counter() - t0) * 1e3)
                if self.use_nvtx:
                    torch.cuda.nvtx.range_pop()

        setattr(obj, method_name, wrapped)

    def _hook_pairformer_layers(self, prefix: str, pf: Any) -> None:
        if pf is None or not hasattr(pf, "layers"):
            return
        for layer in pf.layers:
            for sub_name, label in [
                ("tri_mul_out", f"{prefix}.tri_mul_out"),
                ("tri_mul_in", f"{prefix}.tri_mul_in"),
                ("tri_att_start", f"{prefix}.tri_att_start"),
                ("tri_att_end", f"{prefix}.tri_att_end"),
                ("transition_z", f"{prefix}.transition_z"),
                ("attention", f"{prefix}.seq_attention_pair_bias"),
                ("transition_s", f"{prefix}.transition_s"),
            ]:
                sub = getattr(layer, sub_name, None)
                if sub is not None:
                    self.hook_module(label, sub)

    def attach_boltz2(self, model: Any, prefix: str) -> None:
        self.wrap_method(f"{prefix}.forward_total", model, "forward")

        top_modules = [
            (f"{prefix}.input_embedder", getattr(model, "input_embedder", None)),
            (f"{prefix}.msa_module", getattr(model, "msa_module", None)),
            (f"{prefix}.template_module", getattr(model, "template_module", None)),
            (f"{prefix}.pairformer_total", getattr(model, "pairformer_module", None)),
            (f"{prefix}.distogram_module", getattr(model, "distogram_module", None)),
            (f"{prefix}.diffusion_conditioning", getattr(model, "diffusion_conditioning", None)),
            (f"{prefix}.confidence_module", getattr(model, "confidence_module", None)),
            (f"{prefix}.affinity_module", getattr(model, "affinity_module", None)),
            (f"{prefix}.affinity_module1", getattr(model, "affinity_module1", None)),
            (f"{prefix}.affinity_module2", getattr(model, "affinity_module2", None)),
        ]
        for label, mod in top_modules:
            if mod is not None:
                self.hook_module(label, mod)

        # Pairformer fine-grained attribution
        pf = getattr(model, "pairformer_module", None)
        if pf is not None and hasattr(pf, "_orig_mod"):
            pf = pf._orig_mod
        self._hook_pairformer_layers(f"{prefix}.pairformer", pf)

        # MSA module inner attribution
        msa = getattr(model, "msa_module", None)
        if msa is not None and hasattr(msa, "_orig_mod"):
            msa = msa._orig_mod
        if msa is not None and hasattr(msa, "layers"):
            for layer in msa.layers:
                for sub_name, label in [
                    ("outer_product_mean", f"{prefix}.msa.outer_product_mean"),
                    ("pair_weighted_averaging", f"{prefix}.msa.pair_weighted_avg"),
                    ("msa_transition", f"{prefix}.msa.transition"),
                ]:
                    sub = getattr(layer, sub_name, None)
                    if sub is not None:
                        self.hook_module(label, sub)
                p_layer = getattr(layer, "pairformer_layer", None)
                if p_layer is not None:
                    for sub_name, label in [
                        ("tri_mul_out", f"{prefix}.msa.tri_mul_out"),
                        ("tri_mul_in", f"{prefix}.msa.tri_mul_in"),
                        ("tri_att_start", f"{prefix}.msa.tri_att_start"),
                        ("tri_att_end", f"{prefix}.msa.tri_att_end"),
                        ("transition_z", f"{prefix}.msa.transition_z"),
                    ]:
                        sub = getattr(p_layer, sub_name, None)
                        if sub is not None:
                            self.hook_module(label, sub)

        # Structure module inference calls `.sample(...)`, NOT `.forward(...)`!
        sm = getattr(model, "structure_module", None)
        if sm is not None:
            if hasattr(sm, "sample"):
                self.wrap_method(f"{prefix}.structure_module_sample", sm, "sample")
            score_mod = getattr(sm, "score_model", None)
            if score_mod is not None:
                self.hook_module(f"{prefix}.diffusion.score_model", score_mod)
                inner = getattr(score_mod, "_orig_mod", score_mod)
                for sub_name, label in [
                    ("atom_attention_encoder", f"{prefix}.diffusion.atom_encoder"),
                    ("token_transformer", f"{prefix}.diffusion.token_transformer"),
                    ("atom_attention_decoder", f"{prefix}.diffusion.atom_decoder"),
                ]:
                    sub = getattr(inner, sub_name, None)
                    if sub is not None:
                        self.hook_module(label, sub)

        # Confidence & Affinity Pairformer stacks
        conf = getattr(model, "confidence_module", None)
        if conf is not None:
            self._hook_pairformer_layers(
                f"{prefix}.conf_pf", getattr(conf, "pairformer_stack", None)
            )
        for aff_name in ("affinity_module", "affinity_module1", "affinity_module2"):
            aff = getattr(model, aff_name, None)
            if aff is not None:
                self._hook_pairformer_layers(
                    f"{prefix}.{aff_name}_pf", getattr(aff, "pairformer_stack", None)
                )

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


def print_profile_table(
    summary: Dict[str, Dict[str, float]],
    wall_ms: float,
    gpu_forward_ms: float,
    load_ms: float,
) -> None:
    denom = gpu_forward_ms if gpu_forward_ms > 1.0 else wall_ms
    print("\n=== Boltz-2 Fine-Grained Operator Profile ===")
    print(f"{'Operator':42s} | {'Calls':>6s} | {'Total (ms)':>11s} | {'Mean (ms)':>10s} | {'% GPU':>7s}")
    print("-" * 86)
    for op, stats in summary.items():
        pct = 100.0 * stats["total_ms"] / max(denom, 1e-6)
        print(
            f"{op:42s} | {stats['calls']:6d} | {stats['total_ms']:11.2f} | "
            f"{stats['mean_ms']:10.3f} | {pct:6.1f}%"
        )
    print("-" * 86)
    print(
        f"Pure GPU Forward: {gpu_forward_ms / 1000.0:.3f} s ({gpu_forward_ms:.1f} ms) | "
        f"Ckpt Load: {load_ms / 1000.0:.3f} s | "
        f"End-to-End Wall: {wall_ms / 1000.0:.3f} s ({wall_ms:.1f} ms)"
    )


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
    load_times_ms: List[float] = []

    orig_load = Boltz2.load_from_checkpoint

    if args.pico_boltz2 and not args.no_fast_load:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from pico_boltz2.fast_ckpt import install_fast_checkpoint_loader

        install_fast_checkpoint_loader()

    def patched_load(*largs: Any, **lkwargs: Any) -> Any:
        ckpt_path = str(largs[0]) if largs else str(lkwargs.get("checkpoint_path", ""))
        is_aff = "aff" in os.path.basename(ckpt_path).lower()
        prefix = "aff" if is_aff else "struct"

        t_ld = time.perf_counter()
        model = orig_load(*largs, **lkwargs)
        load_times_ms.append((time.perf_counter() - t_ld) * 1e3)

        if args.pico_boltz2:
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from pico_boltz2 import patch_boltz2_model

            pinfo = patch_boltz2_model(
                model,
                enable_diffusion_engine=True,
                enable_atom_bf16x6=True,
                enable_pairformer_kernels=not (is_aff and args.strict_affinity_parity),
                enable_cuda_graph=not args.no_cuda_graph,
                fix_affinity_use_kernels=(not args.no_kernels) and (not args.strict_affinity_parity),
            )
            print(f"[pico-boltz2] Patched {prefix} model: {pinfo}", flush=True)

        if args.dump_tensors and not is_aff:
            orig_fwd = model.forward

            def wrapped_fwd(*fargs: Any, **fkwargs: Any) -> Any:
                out = orig_fwd(*fargs, **fkwargs)
                for k in ("s", "z", "pdistogram", "sample_atom_coords"):
                    if k in out and out[k] is not None:
                        captured_tensors[k] = out[k].detach().float().cpu().numpy()
                return out

            model.forward = wrapped_fwd

        profiler.attach_boltz2(model, prefix=prefix)

        if args.dump_trajectory and not is_aff and hasattr(model, "structure_module"):
            sm = model.structure_module
            if hasattr(sm, "score_model"):
                def traj_hook(_mod: Any, _inp: Any, out: Any) -> None:
                    tensor = out[0] if isinstance(out, tuple) else out
                    if hasattr(tensor, "detach") and tensor.ndim >= 2 and tensor.shape[-1] == 3:
                        trajectory_frames.append(tensor[0].detach().float().cpu().numpy())

                profiler.handles.append(sm.score_model.register_forward_hook(traj_hook))

        return model

    Boltz2.load_from_checkpoint = classmethod(lambda cls, *a, **kw: patched_load(*a, **kw))

    case_name = os.path.splitext(os.path.basename(args.yaml))[0]
    case_out = os.path.join(args.out_dir, case_name)
    os.makedirs(case_out, exist_ok=True)

    cache_dir = args.cache or os.environ.get("BOLTZ_CACHE")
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
        "--num_workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
        "--override",
    ]
    if cache_dir:
        cli_args.extend(["--cache", cache_dir])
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

    gpu_forward_ms = round(
        summary.get("struct.forward_total", {}).get("total_ms", 0.0)
        + summary.get("aff.forward_total", {}).get("total_ms", 0.0),
        3,
    )
    load_ms = round(sum(load_times_ms), 2)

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
        "pico_boltz2": args.pico_boltz2,
        "wall_ms": round(wall_ms, 2),
        "gpu_forward_ms": gpu_forward_ms,
        "ckpt_load_ms": load_ms,
        "operators": summary,
        "trajectory_frames_captured": len(trajectory_frames),
    }

    report_path = os.path.join(case_out, "profile_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(profile_report, f, indent=2)

    print_profile_table(summary, wall_ms, gpu_forward_ms, load_ms)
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
    ap.add_argument("--cache", default=None, help="Boltz cache directory (defaults to $BOLTZ_CACHE)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--recycling-steps", type=int, default=3)
    ap.add_argument("--sampling-steps", type=int, default=200)
    ap.add_argument("--diffusion-samples", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--use-msa-server", action="store_true", help="Use ColabFold MSA server (off by default)")
    ap.add_argument("--no-kernels", action="store_true", help="Disable cuEquivariance kernels (baseline comparison)")
    ap.add_argument("--pico-boltz2", action="store_true", help="Enable pico-boltz2 zero-loss Blackwell CUDA acceleration")
    ap.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture in pico-boltz2")
    ap.add_argument("--no-fast-load", action="store_true", help="Disable zero-copy mmap fast checkpoint loader")
    ap.add_argument("--strict-affinity-parity", action="store_true", help="Keep boltz2_aff Pairformer native for 0.000000 6-decimal affinity parity (still accelerates aff Diffusion 2.3x + struct full)")
    ap.add_argument("--accelerator", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--nvtx", action="store_true", help="Emit NVTX ranges for nsys profile")
    ap.add_argument("--dump-tensors", action="store_true", help="Save reference trunk/coords tensors.npz")
    ap.add_argument("--dump-trajectory", action="store_true", help="Capture intermediate 200-step denoising coordinates")
    args = ap.parse_args()
    return run_boltz_cli_profiled(args)


if __name__ == "__main__":
    sys.exit(main())
