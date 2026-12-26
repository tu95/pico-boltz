"""
Persistent Warm Inference Daemon for Boltz-2 (`Knife 3B`).

Keeps patched `boltz2_conf.ckpt` (structure) and `boltz2_aff.ckpt` (affinity) resident in GPU VRAM
so repeated predictions pay ZERO checkpoint reload overhead (0.00 s vs 41.5 s cold) and reuse
captured DiffusionTransformer CUDA Graphs across ligands of the same target!

Zero external web framework dependencies (uses Python stdlib `ThreadingHTTPServer`).

Endpoints:
  GET  /health      -> {"status": "ok", "device": ..., "models_loaded": [...], "requests_served": N}
  POST /v1/predict  -> JSON body: {"yaml_path": "..."} or {"yaml_content": "...", "name": "job1"}
                       optional: recycling_steps (3), sampling_steps (200), diffusion_samples (1),
                                 seed (42), out_dir (temp/dir)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

import numpy as np
import torch


class WarmBoltz2Engine:
    """Thread-safe warm resident Boltz-2 inference engine accelerated by pico-boltz2."""

    def __init__(
        self,
        cache_dir: str,
        load_affinity: bool = True,
        enable_cuda_graph: bool = True,
    ) -> None:
        self.cache_dir = cache_dir
        self.load_affinity = load_affinity
        self.enable_cuda_graph = enable_cuda_graph
        self._lock = threading.Lock()
        self.requests_served = 0
        self.struct_model: Any = None
        self.aff_model: Any = None
        self.load_times_s: Dict[str, float] = {}
        self._boot()

    def _boot(self) -> None:
        from boltz.main import (
            Boltz2DiffusionParams,
            BoltzSteeringParams,
            MSAModuleArgs,
            PairformerArgsV2,
        )
        from boltz.model.models.boltz2 import Boltz2

        from pico_boltz2.fast_ckpt import install_fast_checkpoint_loader
        from pico_boltz2.patch_boltz2 import patch_boltz2_model

        install_fast_checkpoint_loader()

        common_kwargs = dict(
            strict=True,
            map_location="cpu",
            diffusion_process_args=Boltz2DiffusionParams().__dict__,
            pairformer_args=PairformerArgsV2().__dict__,
            msa_args=MSAModuleArgs().__dict__,
            steering_args=BoltzSteeringParams().__dict__,
            ema=False,
            use_kernels=True,
        )

        struct_ckpt = os.path.join(self.cache_dir, "boltz2_conf.ckpt")
        t0 = time.perf_counter()
        self.struct_model = Boltz2.load_from_checkpoint(struct_ckpt, **common_kwargs)
        self.struct_model.eval().cuda()
        patch_boltz2_model(
            self.struct_model,
            enable_cuda_graph=self.enable_cuda_graph,
            fix_affinity_use_kernels=True,
        )
        torch.cuda.synchronize()
        self.load_times_s["struct"] = round(time.perf_counter() - t0, 3)

        if self.load_affinity:
            aff_ckpt = os.path.join(self.cache_dir, "boltz2_aff.ckpt")
            if os.path.exists(aff_ckpt):
                t1 = time.perf_counter()
                self.aff_model = Boltz2.load_from_checkpoint(
                    aff_ckpt, affinity_mw_correction=False, **common_kwargs
                )
                self.aff_model.eval().cuda()
                patch_boltz2_model(
                    self.aff_model,
                    enable_cuda_graph=self.enable_cuda_graph,
                    fix_affinity_use_kernels=True,
                )
                torch.cuda.synchronize()
                self.load_times_s["aff"] = round(time.perf_counter() - t1, 3)

    def predict(self, req: Dict[str, Any]) -> Dict[str, Any]:
        import boltz.main as boltz_main
        from boltz.model.models.boltz2 import Boltz2

        yaml_path = req.get("yaml_path")
        yaml_content = req.get("yaml_content")
        cleanup_yaml = False
        if not yaml_path and yaml_content:
            name = str(req.get("name", f"job_{int(time.time() * 1000)}")).replace("/", "_")
            tmp_in = tempfile.mkdtemp(prefix="pico_boltz2_in_")
            yaml_path = os.path.join(tmp_in, f"{name}.yaml")
            with open(yaml_path, "w", encoding="utf-8") as f:
                f.write(yaml_content)
            cleanup_yaml = True
        if not yaml_path or not os.path.exists(yaml_path):
            raise FileNotFoundError(f"YAML input not found: {yaml_path}")

        out_dir = req.get("out_dir") or tempfile.mkdtemp(prefix="pico_boltz2_out_")
        os.makedirs(out_dir, exist_ok=True)

        seed = int(req.get("seed", 42))
        recycling_steps = int(req.get("recycling_steps", 3))
        sampling_steps = int(req.get("sampling_steps", 200))
        diffusion_samples = int(req.get("diffusion_samples", 1))

        with self._lock:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

            # Intercept load_from_checkpoint to return our already-warm GPU model in 0.000 s!
            orig_load = Boltz2.load_from_checkpoint

            def warm_load(cls: Any, checkpoint_path: Any, *args: Any, **kwargs: Any) -> Any:
                is_aff = "aff" in os.path.basename(str(checkpoint_path)).lower()
                model = self.aff_model if (is_aff and self.aff_model is not None) else self.struct_model
                if "predict_args" in kwargs and kwargs["predict_args"] is not None:
                    model.predict_args = kwargs["predict_args"]
                if "affinity_mw_correction" in kwargs and hasattr(model, "affinity_mw_correction"):
                    model.affinity_mw_correction = kwargs["affinity_mw_correction"]
                model.eval()
                return model

            Boltz2.load_from_checkpoint = classmethod(warm_load)
            t0 = time.perf_counter()
            try:
                cli_args = [
                    yaml_path,
                    "--out_dir", out_dir,
                    "--cache", self.cache_dir,
                    "--model", "boltz2",
                    "--recycling_steps", str(recycling_steps),
                    "--sampling_steps", str(sampling_steps),
                    "--diffusion_samples", str(diffusion_samples),
                    "--num_workers", "0",
                    "--seed", str(seed),
                    "--override",
                ]
                boltz_main.predict.main(args=cli_args, standalone_mode=False)
                torch.cuda.synchronize()
            finally:
                Boltz2.load_from_checkpoint = orig_load
                if cleanup_yaml:
                    try:
                        os.remove(yaml_path)
                    except OSError:
                        pass

            wall_s = round(time.perf_counter() - t0, 3)
            self.requests_served += 1

        # Collect outputs
        cif_files = sorted(glob.glob(os.path.join(out_dir, "**", "*_model_0.cif"), recursive=True))
        conf_files = sorted(glob.glob(os.path.join(out_dir, "**", "confidence_*_model_0.json"), recursive=True))
        aff_files = sorted(glob.glob(os.path.join(out_dir, "**", "affinity_*.json"), recursive=True))

        resp: Dict[str, Any] = {
            "status": "ok",
            "wall_s": wall_s,
            "ckpt_load_s": 0.0,
            "out_dir": out_dir,
            "cif_path": cif_files[0] if cif_files else None,
        }
        if conf_files:
            with open(conf_files[0], "r", encoding="utf-8") as f:
                resp["confidence"] = json.load(f)
        if aff_files:
            with open(aff_files[0], "r", encoding="utf-8") as f:
                resp["affinity"] = json.load(f)
        return resp


def serve(host: str, port: int, cache_dir: str, load_affinity: bool = True) -> None:
    print(f"[pico-boltz2] Booting warm Boltz-2 daemon (cache={cache_dir})...", flush=True)
    engine = WarmBoltz2Engine(cache_dir=cache_dir, load_affinity=load_affinity)
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"[pico-boltz2] Ready on http://{host}:{port} | device={dev_name} | "
        f"cold_boot={engine.load_times_s} | VRAM={torch.cuda.memory_allocated() / 1024**3:.2f} GiB",
        flush=True,
    )

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "device": dev_name,
                        "models_loaded": [
                            k for k, m in (("struct", engine.struct_model), ("aff", engine.aff_model)) if m is not None
                        ],
                        "boot_load_s": engine.load_times_s,
                        "vram_allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 2),
                        "requests_served": engine.requests_served,
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/predict":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 16 * 1024 * 1024:
                    self._send_json(400, {"error": "invalid content length"})
                    return
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                res = engine.predict(req)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"status": "error", "error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[pico-boltz2-http] {self.address_string()} - {fmt % args}", flush=True)

    srv = ThreadingHTTPServer((host, port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="pico-boltz2 Persistent Warm Inference Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--cache", default=os.environ.get("BOLTZ_CACHE", os.path.expanduser("~/.boltz")))
    ap.add_argument("--no-affinity", action="store_true")
    args = ap.parse_args()
    serve(args.host, args.port, args.cache, load_affinity=not args.no_affinity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
