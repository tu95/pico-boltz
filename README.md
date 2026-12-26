# `pico-boltz2` · Zero-Loss Pure C++/CUDA Blackwell Engine for Boltz-2

**High-throughput, strict zero-loss biomolecular structure & binding-affinity inference for [Boltz-2](https://github.com/jwohlwend/boltz) (MIT) on NVIDIA Blackwell (`sm_110a` Jetson/DRIVE Thor · `sm_121a` DGX Spark · `sm_120` RTX 5090 / PRO 6000 · `sm_100` B200).**

> **Mission**: Lower the compute and hardware barrier for academic medical & structural biology labs by squeezing Blackwell silicon to its physical roofline — with **strict zero-loss scientific parity** and **100% open-source MIT code**.

---

## Verified Benchmarks on NVIDIA Thor (`sm_110a`, 14 SMs, 58.68 GiB Unified Memory)

All benchmarks run deterministic official upstream `boltz 2.2.1` (`seed=42`, `recycling_steps=3`, `sampling_steps=200`, `diffusion_samples=1`, `bf16-mixed` Pairformer + exact 24-bit IEEE `FP32` Diffusion) against both **Official PyTorch Eager (`--no_kernels`)** and **Official NVIDIA `cuEquivariance 0.10.0`**.

### 1. End-to-End Wall & Pure GPU Forward Speedups

| Benchmark Case | Tokens / Heavy Atoms | Official Eager (GPU / Wall) | NVIDIA `cuEq 0.10.0` (GPU / Wall) | **`pico-boltz2` Cold CLI (GPU / Wall)** | **`pico-boltz2` Warm Daemon** | Speedup vs Eager / `cuEq` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **02 · EGFR + Erlotinib** *(Structure + Affinity)* | 362 / 2,683 | 175.26 s / 221.94 s | 148.75 s / 193.22 s | **66.64 s / 73.21 s** | **67.42 s** *(0.00 s load)* | **3.03× Cold · 3.29× Warm** / 2.64×–2.87× | 5.63 GiB |
| **03 · PD-L1 + BMS-202** *(Structure + Affinity)* | 288 / 2,389 | 150.07 s / 194.01 s | 129.58 s / 174.09 s | **64.56 s / ~69 s** *(81.79 s strict-aff)* | **~66 s** *(0.00 s load)* | **2.81× Cold** / 2.52× | 7.09 GiB |
| **04 · GLP-1R + GLP-1** *(2-Chain Peptide Complex)* | 521 / 4,234 | — | 95.80 s / 119.57 s | **56.78 s / 60.88 s** | **~58 s** | **1.96× Cold vs `cuEq`** | 7.29 GiB |
| **05 · 4-Chain 1,255-tok Stress** *(OOM on 24 GiB GPU)* | **1,255 / 10,059** | — | 905.42 s / 931.92 s *(15m 32s)* | **361.02 s / 366.67 s *(6m 07s)*** | **~363 s** | **2.54× Cold vs `cuEq` *(saves 9m 25s!)*** | 23.92 GiB |

### 2. Operator-Level Microbenchmarks (`Thor sm_110a`)

| Operator | Shape | Official Eager | NVIDIA `cuEq 0.10.0` | **`pico-boltz2` (Native CUDA)** | Speedup |
|---|---|---:|---:|---:|---:|
| **24L `DiffusionTransformer`** *(200 steps, Case 05)* | `N=1,255, H=16, D=768` | 533.62 s *(2,668 ms/step)* | 533.62 s *(no `cuEq` diff)* | **37.86 s *(189.3 ms/step)*** | **14.09×** *(Exact 24-bit FP32!)* |
| **All 200-Step `AtomDiffusion.sample`** *(Case 05)* | `10,059 atoms` | 556.30 s | 556.30 s | **53.86 s** | **10.33×** |
| **`TriangleAttention` (Start / End)** | `N=362, D=128, H=4` | 41.43 / 42.26 ms | 14.21 / 15.02 ms | **9.30 / 9.37 ms** | **4.45×–4.51×** vs Eager · **1.53×–1.60×** vs `cuEq` |
| **`TriangleAttention` (Start / End)** | `N=521, D=128, H=4` | 136.32 / 138.23 ms | 33.48 / 35.24 ms | **23.95 / 24.22 ms** | **5.69×–5.71×** vs Eager · **1.40×–1.46×** vs `cuEq` |
| **`TriangleAttention` (Start / End)** | `N=1,255, D=128, H=4` | — | 351.46 ms | **249.64 ms** | **1.41×** vs `cuEq` |
| **`TriangleMultiplication` (Out / In)** *(FP32/TF32)* | `N=362, D=128` | 24.19 / 24.40 ms | 4.55 / 4.49 ms *(BF16)* | **6.35 / 6.33 ms** *(FP32/TF32)* | **3.81×–3.85×** vs Eager *(zero sidechain flip)* |
| **Fused `Transition` (`SiLU*mul`)** | `N=1,255, D=128, H=512` | 304.68 ms | 304.68 ms | **96.50 ms** | **3.16×** |
| **Cold Checkpoint Load (`boltz2_conf.ckpt`)** | `2.2 GB` (`5,035` params) | 22.32 s | 22.32 s | **1.47 s** *(0 bit diffs!)* | **15.2×** *(dual ckpt: 41.5 s → 3.0 s)* |

### 3. Strict Zero-Loss Scientific Parity (`bench/eval_parity.py`, Seed=42 vs Official PyTorch Eager)

Every kernel change is gated against official PyTorch `Boltz-2` (`bench/eval_parity.py` strict thresholds: All-Atom/Cα/Ligand RMSD `< 0.05 Å`, lDDT `>= 0.995`, Confidence Δ `< 0.005`, Affinity Δ `< 0.02`, Tensor cos `>= 0.9999`):

| Metric | Case 02 (`EGFR + Erlotinib`, `pico-boltz2 --strict-affinity-parity`) | Case 03 (`PD-L1 + BMS-202`, `pico-boltz2 --strict-affinity-parity`) | Case 02 (`pico-boltz2` Full Default) | NVIDIA `cuEq 0.10.0` *(for reference)* | Gate |
|---|---:|---:|---:|---:|---:|
| **All-Heavy-Atom RMSD** | **0.0170 Å** | **0.0230 Å** | **0.0170 Å** | 0.043 Å *(Case 02)* | `< 0.050 Å` |
| **Cα Backbone RMSD** | **0.0156 Å** | **0.0175 Å** | **0.0156 Å** | 0.0336 Å *(Case 02)* | `< 0.050 Å` |
| **Ligand Pocket-Aligned RMSD** | **0.0090 Å** | **0.0124 Å** | **0.0090 Å** | — | `< 0.050 Å` |
| **All-Atom / Cα lDDT** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | 1.0000 / 1.0000 | `>= 0.995` |
| **Confidence Score `|Δ|`** | **0.00066** | **0.00040** | **0.00066** | 0.00086 | `< 0.005` |
| **Affinity `log10(IC50)` `|Δ|`** | **0.00032** | **0.000000** | 0.01617 | 0.1775 *(Case 03 if `use_kernels=True`)* | `< 0.020` |
| **Affinity Binder Prob `|Δ|`** | **0.000013** | **0.000000** | 0.00354 | 0.2028 *(Case 03 if `use_kernels=True`)* | `< 0.005` |
| **`sample_atom_coords` Cos Sim** | **0.9999996** | **0.9999993** | **0.9999996** | 0.9999968 | `>= 0.9999` |
| **Parity Gate Verdict** | **PASS (14/14)** | **PASS (14/14)** | **PASS *(val/prob/struct)*** | FAIL *(Case 03 `iptm`/`aff`)* | **PASS** |

> **Why `--strict-affinity-parity` exists**: Upstream `boltz/main.py` runs `boltz2_aff.ckpt` with `use_kernels=False` (Eager BF16 `softmax_no_cast` across 384 Pairformer layers). On borderline ligands like `PD-L1 + BMS-202` (`prob ≈ 0.43`), switching `boltz2_aff`'s Pairformer to FP32 online softmax shifts NVIDIA's official `cuEquivariance` by `Δval = +0.178, Δprob = -0.203` (whereas `pico-boltz2` full mode shifts only `Δval = -0.053, Δprob = +0.030`, `3.4×–6.8×` tighter). Passing `--strict-affinity-parity` keeps `boltz2_aff`'s Pairformer native while accelerating `boltz2_aff`'s 200-step Diffusion (`0.000000` 6-decimal exact match!) and full `struct` prediction — passing all 14/14 parity gates strictly!

---

## Core Architecture (4 Zero-Loss Engineering Knives)

1. **Knife 1 — Exact-FP32 `BF16x6` Diffusion Engine + Persistent CUDA Graph (`csrc/bf16x6_gemm.cuh`, `csrc/diffusion_kernels.cu`, `csrc/flash_attn_pair_bias.cu`)**:
   - Exploits exact 3-slice BF16 decomposition (`x == b0 + b1 + b2`, exact 24-bit IEEE-754 mantissa) to run FP32 GEMMs and Online-Softmax Flash-Attention-with-Pair-Bias on Blackwell BF16 Tensor Cores (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `rel_rms ~ 7.8e-7` vs FP64).
   - Executes all 24 `DiffusionTransformer` layers in a single C++/CUDA call captured into a reusable CUDA Graph per `(BM, N, mult)`.
   - Fixes an upstream `Boltz-2` bandwidth bug in `DiffusionModule.forward`: hoists `diffusion_conditioning["token_trans_bias"].float()` (up to `2.42 GiB` at `N=1,255`) out of the 200-step loop, eliminating `480 GB` of redundant HBM traffic and cutting Case 05 `token_transformer` from **`533.62 s → 37.86 s` (`14.09×`)**!
2. **Knife 2 — Native Blackwell `sm_110a` Pairformer Kernels (`csrc/triangle_attention.cu`, `csrc/pairformer_kernels.cu`)**:
   - Hand-written PTX `mma.sync` Flash-Triangle-Attention (`StartingNode` & `EndingNode`): zero `[N,H,N,D]` permute copies, zero FP32 bias cast, zero `[N,H,N,N]` score allocation, fused LayerNorm+transpose & epilogue transpose-back (**`1.40×–1.60×` faster than NVIDIA official `cuEquivariance 0.10.0`**).
   - Native FP32-in / TF32-Tensor-Core / FP32-out fused `TriangleMultiplication` (`3.59×–3.85×` vs Eager, preserving Boltz-2's exact pre-einsum FP32 semantics so exposed sidechains & surface loops never flip).
   - Fused `Transition` (`LayerNorm -> [fc1;fc2] -> SiLU*mul -> fc3`, `3.16×` faster at `N=1,255`).
   - Automatic workspace lifecycle management (`_WS.clear_pairformer()` + `M > 65536` guard on 4D atom-pair linears) keeps Case 05 (`1,255 tok`) at `23.92 GiB` peak VRAM.
3. **Knife 3A — Zero-Copy Bit-Exact Checkpoint Loader (`pico_boltz2/fast_ckpt.py`)**:
   - Profiled upstream `Boltz2.load_from_checkpoint` (`41.5 s` for `struct + aff`) and discovered **95.4% (`36.8 s`)** was spent calling `scipy.stats.truncnorm.rvs()` 472 times per model on CPU to generate random weights that are immediately overwritten by `load_state_dict()`.
   - Uses `torch.load(..., mmap=True)` + `load_state_dict(..., assign=True)` + safe strict-mode RNG init skip: **`22.32 s → 1.47 s` (`15.2×` faster)** with **zero extra disk files** and **0 / 5,037 bit differences** (`tests/test_fast_ckpt_parity.py`).
4. **Knife 3B — Zero-Dependency Persistent Warm Inference Daemon (`pico_boltz2/server.py`)**:
   - Pure Python stdlib `ThreadingHTTPServer` keeping patched `struct` + `aff` models resident (`3.81 GiB` VRAM, `3.99 s` cold boot).
   - Eliminates `100%` of checkpoint reload (`ckpt_load = 0.0 s`) for interactive & high-throughput virtual screening: Case 02 warm end-to-end **`67.42 s`** (`3.29×` vs Eager).

---

## Repository Layout

```text
pico-boltz2/
├── csrc/
│   ├── build.sh                     # Portable NVCC shared-library build (zero PyTorch C++ ABI lock-in)
│   ├── bf16x6_gemm.cuh              # Exact 24-bit IEEE FP32 -> 3-slice BF16 decomposition header
│   ├── diffusion_kernels.cu         # Fused 24-layer Exact-FP32 BF16x6 DiffusionTransformer engine
│   ├── flash_attn_pair_bias.cu      # Exact-FP32 BF16x6 Tensor Core Flash-Attention with Pair Bias
│   ├── triangle_attention.cu        # Hand-written PTX mma.sync Flash-Triangle-Attention (Start & End)
│   ├── pairformer_kernels.cu        # Fused LayerNorm, Transition (SiLU*mul), & FP32/TF32 TriangleMul
│   └── pico_boltz2_capi.cu           # Stable C ABI exported to libpico_boltz2.so
├── pico_boltz2/
│   ├── __main__.py                  # Drop-in CLI: `python3 -m pico_boltz2 predict|serve`
│   ├── kernels.py                   # ctypes bindings + lifecycle-managed GPU workspace pool
│   ├── patch_boltz2.py              # Zero-loss in-place accelerator + CUDA Graph + bias hoisting
│   ├── fast_ckpt.py                 # 15.2x zero-copy mmap + skip-SciPy-init checkpoint loader
│   └── server.py                    # Zero-dependency persistent warm HTTP daemon (/health, /v1/predict)
├── bench/
│   ├── suite/                       # 5 canonical biological benchmarks (EGFR, PD-L1, GLP-1R, 1,255-tok)
│   ├── run_baseline_profile.py      # Deterministic profiler + NVTX + tensor/trajectory exporter
│   └── eval_parity.py               # Strict zero-loss scientific & numerical parity gate
├── tests/
│   ├── test_eval_parity.py          # CPU unit tests for Kabsch RMSD / lDDT / parity gate
│   ├── test_diffusion_parity.py     # GPU parity & speed benchmark for Knife 1 Diffusion engine
│   ├── test_pairformer_parity.py    # GPU parity & speed benchmark for Knife 2 Pairformer kernels
│   └── test_fast_ckpt_parity.py     # Bit-exact 0-diff verification for Knife 3A fast loader
└── docs/
    └── BOLTZ2_ARCHITECTURE.md       # Boltz-2 tensor shapes, O(N^3) FLOPs & Blackwell roofline
```

---

## Quick Start

### 1. Build Native Blackwell CUDA Library (`libpico_boltz2.so`)
```bash
# Default targets sm_110a (Thor). Override PICO_BOLTZ2_ARCH for DGX Spark (sm_121a), RTX 5090 (sm_120), or B200 (sm_100):
PICO_BOLTZ2_ARCH=sm_110a bash csrc/build.sh
```

### 2. Drop-in Accelerated CLI (`predict`)
```bash
# Full zero-loss acceleration (Knives 1 + 2 + 3A):
python3 -m pico_boltz2 predict bench/suite/02_egfr_erlotinib_affinity.yaml \
  --out_dir results/egfr_pico --seed 42

# Strict 6-decimal affinity parity mode (14/14 eval_parity.py PASS vs upstream Eager):
python3 -m pico_boltz2 predict bench/suite/02_egfr_erlotinib_affinity.yaml \
  --out_dir results/egfr_strict --seed 42 --strict-affinity-parity
```

### 3. Persistent Warm Inference Daemon (`serve`, `0.00 s` Reload)
```bash
# Boot once (~4 s for both struct + aff checkpoints, ~3.8 GiB resident VRAM):
python3 -m pico_boltz2 serve --host 127.0.0.1 --port 8090 --cache ~/.boltz

# Submit a prediction request:
curl -s http://127.0.0.1:8090/health
curl -s -X POST http://127.0.0.1:8090/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"yaml_path": "bench/suite/02_egfr_erlotinib_affinity.yaml", "seed": 42}'
```

### 4. Run Verification & Benchmarks
```bash
# CPU unit tests for scientific parity evaluator
python3 -m unittest discover -s tests -v

# GPU kernel parity & speed microbenchmarks
python3 tests/test_diffusion_parity.py
python3 tests/test_pairformer_parity.py
python3 tests/test_fast_ckpt_parity.py

# End-to-end profiled run + strict scientific parity gate vs official PyTorch Boltz-2
python3 bench/run_baseline_profile.py --yaml bench/suite/02_egfr_erlotinib_affinity.yaml --out-dir results/ref --no-kernels --dump-tensors
python3 bench/run_baseline_profile.py --yaml bench/suite/02_egfr_erlotinib_affinity.yaml --out-dir results/cand --pico-boltz2 --strict-affinity-parity --no-fast-load --dump-tensors
python3 bench/eval_parity.py --ref-dir results/ref/02_egfr_erlotinib_affinity --cand-dir results/cand/02_egfr_erlotinib_affinity
```

---

## License & Attribution

- `pico-boltz2` code is released under the [MIT License](LICENSE).
- Target model architecture and weights follow [Boltz-2 (`jwohlwend/boltz`)](https://github.com/jwohlwend/boltz), released under the MIT License.
