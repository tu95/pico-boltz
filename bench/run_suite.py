#!/usr/bin/env python3
"""Run all benchmark YAMLs in bench/suite/ and emit a consolidated Markdown + JSON summary."""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full pico-boltz2 benchmark & operator profile suite")
    ap.add_argument("--suite-dir", default="bench/suite")
    ap.add_argument("--out-dir", default="results/baseline_official")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--recycling-steps", type=int, default=3)
    ap.add_argument("--sampling-steps", type=int, default=200)
    ap.add_argument("--no-kernels", action="store_true")
    ap.add_argument("--dump-tensors", action="store_true")
    ap.add_argument("--dump-trajectory", action="store_true")
    args = ap.parse_args()

    yamls = sorted(glob.glob(os.path.join(args.suite_dir, "*.yaml")))
    if not yamls:
        print(f"No YAML files found in {args.suite_dir}", file=sys.stderr)
        return 1

    rows = []
    for y in yamls:
        cmd = [
            sys.executable,
            "bench/run_baseline_profile.py",
            "--yaml",
            y,
            "--out-dir",
            args.out_dir,
            "--seed",
            str(args.seed),
            "--recycling-steps",
            str(args.recycling_steps),
            "--sampling-steps",
            str(args.sampling_steps),
        ]
        if args.no_kernels:
            cmd.append("--no-kernels")
        if args.dump_tensors:
            cmd.append("--dump-tensors")
        if args.dump_trajectory:
            cmd.append("--dump-trajectory")

        print(f"\n>>> Running {os.path.basename(y)} ...")
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"[FAIL] {y} exited with {rc}", file=sys.stderr)
            return rc

        case = os.path.splitext(os.path.basename(y))[0]
        rp = os.path.join(args.out_dir, case, "profile_report.json")
        if os.path.exists(rp):
            rows.append(json.load(open(rp, "r", encoding="utf-8")))

    summary_path = os.path.join(args.out_dir, "suite_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("\n## pico-boltz2 Suite Summary")
    print("| Case | Wall (s) | Peak VRAM (GiB) | Pairformer (s) | Diffusion (s) | Top Hotspot |")
    print("| :--- | ---: | ---: | ---: | ---: | :--- |")
    for r in rows:
        ops = r.get("operators", {})
        pf_s = ops.get("pairformer_total", {}).get("total_ms", 0.0) / 1000.0
        diff_s = ops.get("structure_module_total", {}).get("total_ms", 0.0) / 1000.0
        sub_ops = [(k, v["total_ms"]) for k, v in ops.items() if k.startswith("pairformer.")]
        top_op = max(sub_ops, key=lambda x: x[1])[0] if sub_ops else "-"
        print(
            f"| `{r['case']}` | {r['wall_ms']/1000.0:.2f} | {r['peak_vram_allocated_gib']:.2f} | "
            f"{pf_s:.2f} | {diff_s:.2f} | `{top_op}` |"
        )
    print(f"\nSaved -> {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
