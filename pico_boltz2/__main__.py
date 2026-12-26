"""
CLI entry point for pico-boltz2:
  python3 -m pico_boltz2 predict <input.yaml> [boltz predict flags...]
  python3 -m pico_boltz2 serve --host 127.0.0.1 --port 8090 [--cache ~/.boltz]
"""

from __future__ import annotations

import os
import sys
from typing import Any, List


def _cmd_predict(argv: List[str]) -> int:
    import boltz.main as boltz_main
    from boltz.model.models.boltz2 import Boltz2

    from pico_boltz2.fast_ckpt import install_fast_checkpoint_loader
    from pico_boltz2.patch_boltz2 import patch_boltz2_model

    no_fast_load = "--no-fast-load" in argv
    no_cuda_graph = "--no-cuda-graph" in argv
    strict_aff = "--strict-affinity-parity" in argv
    clean_argv = [
        a for a in argv if a not in ("--no-fast-load", "--no-cuda-graph", "--strict-affinity-parity")
    ]

    if not no_fast_load:
        install_fast_checkpoint_loader()

    orig_load = Boltz2.load_from_checkpoint

    def patched_load(cls: Any, *args: Any, **kwargs: Any) -> Any:
        ckpt_path = str(args[0]) if args else str(kwargs.get("checkpoint_path", ""))
        is_aff = "aff" in os.path.basename(ckpt_path).lower()
        model = orig_load(*args, **kwargs)
        pinfo = patch_boltz2_model(
            model,
            enable_diffusion_engine=True,
            enable_atom_bf16x6=True,
            enable_pairformer_kernels=not (is_aff and strict_aff),
            enable_cuda_graph=not no_cuda_graph,
            fix_affinity_use_kernels=not strict_aff,
        )
        print(f"[pico-boltz2] Accelerated model ready: {pinfo}", flush=True)
        return model

    Boltz2.load_from_checkpoint = classmethod(patched_load)
    try:
        boltz_main.predict.main(args=clean_argv, standalone_mode=False)
    finally:
        Boltz2.load_from_checkpoint = orig_load
    return 0


def _cmd_serve(argv: List[str]) -> int:
    from pico_boltz2.server import main as serve_main

    sys.argv = ["pico-boltz2 serve"] + argv
    return serve_main()


def main(argv: List[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(
            "pico-boltz2: Zero-Loss Blackwell CUDA Accelerator for Official Boltz-2\n"
            "\n"
            "Usage:\n"
            "  python3 -m pico_boltz2 predict <input.yaml> [official boltz predict options]\n"
            "  python3 -m pico_boltz2 serve [--host 127.0.0.1] [--port 8090] [--cache ~/.boltz]\n"
        )
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "predict":
        return _cmd_predict(rest)
    if cmd == "serve":
        return _cmd_serve(rest)
    print(f"[pico-boltz2] Unknown subcommand: {cmd} (expected 'predict' or 'serve')", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
