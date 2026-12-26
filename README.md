# pico-boltz2

Pure C++ / CUDA / PTX inference engine for **[Boltz-2](https://github.com/jwohlwend/boltz)** biomolecular structure and binding-affinity prediction on NVIDIA Blackwell (`sm_110a` Thor · `sm_121a` DGX Spark · `sm_120` RTX 5090 / PRO 6000 · `sm_100` B200).

## Core Technology & Principles

- **Strict Zero-Loss Principle**: Preserves Boltz-2's native `BF16` Pairformer and exact 24-bit IEEE-754 `FP32` Diffusion — zero quantization, zero pruning, zero low-rank approximation, zero step skipping. All structure and affinity outputs pass strict parity checks (`bench/eval_parity.py`, 14/14 PASS).
- **Exact-FP32 `BF16×6` Diffusion Engine**: 3-slice exact BF16 Tensor Core decomposition (`cos_sim = 1.000000000`, `rel_rms ~ 1.6e-7`), fused 24-layer `DiffusionTransformer` + persistent CUDA Graph, and hoisted `token_trans_bias` casting.
- **Native Blackwell Pairformer Kernels**: Hand-written PTX `mma.sync` Flash-Triangle-Attention (`Start`/`End`) without `O(N³)` score materialization, FP32-accumulated `TriangleMultiplication`, and fused `Transition`.
- **Zero-Copy Loader & Persistent Warm Daemon**: `mmap` + `assign=True` bit-exact checkpoint loader (`0 / 5,037` bit diffs) and stdlib HTTP daemon (`0.00 s` model reload per request).

---

## Verified Benchmarks (NVIDIA Thor `sm_110a` · 14 SMs · Full 200 Diffusion Steps)

### 1. End-to-End Inference (`boltz 2.2.1`, `recycling=3`, `sampling_steps=200`)

| Benchmark Case | Tokens / Heavy Atoms | GPU Time | Cold CLI Wall | Warm Daemon | Peak VRAM | Parity (`--strict-affinity-parity`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **02 · EGFR + Erlotinib** *(Struct + Aff)* | 362 / 2,683 | **66.64 s** | **73.21 s** | **67.42 s** | 5.63 GiB | 14/14 PASS · RMSD `0.0170 Å` · lDDT `1.0000` · `aff_prob Δ 1.25e-5` |
| **03 · PD-L1 + BMS-202** *(Struct + Aff)* | 288 / 2,389 | **64.56 s** | **~69 s** | **~66 s** | 7.09 GiB | 14/14 PASS · RMSD `0.0230 Å` · lDDT `1.0000` · `aff Δ 0.000000` |
| **04 · GLP-1R + GLP-1** *(Struct)* | 521 / 4,234 | **56.78 s** | **60.88 s** | **~58 s** | 7.29 GiB | — |
| **05 · 4-Chain Complex** *(Struct)* | 1,255 / 10,059 | **361.02 s** | **366.67 s** | **~363 s** | 23.92 GiB | — |

### 2. Core Operator Latency (`sm_110a`)

| Operator | Shape | Measured Latency | Numerical Precision |
| :--- | :--- | ---: | :--- |
| 24L `DiffusionTransformer` *(200 steps)* | `N=1,255, H=16, D=768` | **37.86 s** (`189.3 ms/step`) | Exact 24-bit FP32 (`cos = 1.000000000`) |
| `TriangleAttention` (Start / End) | `N=362` / `N=521` / `N=1,255` | **9.35** / **23.95** / **249.64 ms** | Native `BF16` (`cos >= 0.99997`) |
| `TriangleMultiplication` (Out / In) | `N=362, D=128` | **6.38 / 6.38 ms** | FP32-accumulated (`cos = 0.999994`) |
| Fused `Transition` (`SiLU*mul`) | `N=1,255, D=128, H=512` | **96.50 ms** | Native `BF16` (`cos = 0.999993`) |
| Checkpoint Load (`boltz2_conf.ckpt`) | `2.2 GB` (`5,035` params + `2` bufs) | **1.36 s** | Bit-exact (`0` diffs) |

---

## Quick Start

```bash
git clone https://github.com/tu95/pico-boltz2.git && cd pico-boltz2

# 1. Build libpico_boltz2.so (override PICO_BOLTZ2_ARCH for sm_121a / sm_120 / sm_100)
PICO_BOLTZ2_ARCH=sm_110a bash csrc/build.sh

# 2. CLI prediction (add --strict-affinity-parity for strict 6-decimal affinity parity)
python3 -m pico_boltz2 predict bench/suite/02_egfr_erlotinib_affinity.yaml --out_dir results/egfr --seed 42

# 3. Persistent warm HTTP daemon (3.99 s boot, 3.81 GiB resident VRAM, 0.00 s reload)
python3 -m pico_boltz2 serve --host 127.0.0.1 --port 8090 --cache ~/.boltz

# 4. Run test suites
python3 -m unittest discover -s tests -v
python3 tests/test_diffusion_parity.py && python3 tests/test_pairformer_parity.py && python3 tests/test_fast_ckpt_parity.py
```

Architecture notes live in [`docs/BOLTZ2_ARCHITECTURE.md`](docs/BOLTZ2_ARCHITECTURE.md); version history lives in [Releases](https://github.com/tu95/pico-boltz2/releases).

## License & Attribution

- `pico-boltz2` is released under the [MIT License](LICENSE).
- Target model architecture and weights: [Boltz-2 (`jwohlwend/boltz`)](https://github.com/jwohlwend/boltz) (`https://github.com/jwohlwend/boltz`, MIT License).
