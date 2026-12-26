# `pico-boltz` · Zero-Loss Pure C++/CUDA Blackwell Engine for Boltz-2

**High-throughput, strict zero-loss biomolecular structure & binding-affinity inference for [Boltz-2](https://github.com/jwohlwend/boltz) (MIT) on NVIDIA Blackwell (`sm_110a` Jetson/DRIVE Thor · `sm_121a` DGX Spark · `sm_120` RTX 5090 / PRO 6000 · `sm_100` B200).**

> **Mission**: Lower the compute and hardware barrier for academic medical & structural biology labs by squeezing Blackwell silicon to its physical roofline — with **zero precision degradation** and **open-source MIT code**.

---

## Core Engineering Iron Laws

1. **Strict Zero-Loss Scientific Parity (No Lossy Hacks, Ever)**
   - Biomolecular folding and drug-affinity prediction are unforgiving: a `0.5 Å` atomic drift can ruin binding free-energy accuracy.
   - `pico-boltz` preserves Boltz-2's native `BF16` / `FP32` arithmetic semantics. **No lossy low-bit weight quantization, no token/pair pruning, no skipped recycles.**
   - Every kernel and runtime change must pass `bench/eval_parity.py` under identical fixed random seeds against official upstream PyTorch `Boltz-2`:
     - **Layer-level tensor parity**: relative RMS / cosine / max-abs checks on Pairformer `(s, z)`, Distogram, AtomDiffusion score, Confidence, and Affinity heads.
     - **Scientific structure parity**: Kabsch-aligned **Cα RMSD**, **All-Atom RMSD**, **Ligand Heavy-Atom RMSD**, and **lDDT** against official Boltz-2 reference predictions.
     - **Confidence & Affinity parity**: `pLDDT`, `pTM`, `ipTM`, `affinity_probability_binary`, and `affinity_pred_value` ($\log_{10}(\text{IC}_{50})$) MAE gates.

2. **Profile-First Optimization (No Blind Kernel Writing)**
   - Before writing a single custom CUDA kernel, `bench/run_baseline_profile.py` establishes an exact, reproducible baseline across 5 canonical biological benchmarks (`N ≈ 200 → 1,200+` tokens) and captures:
     - Per-module & per-operator CUDA event wall times (`InputEmbedder`, `MSAModule`, `Pairformer` [`tri_mul_out`, `tri_mul_in`, `tri_att_start`, `tri_att_end`, `transition_z`, `seq_attn`, `transition_s`], `DiffusionConditioning`, `AtomDiffusion` [200 steps], `ConfidenceModule`, `AffinityModule`).
     - Peak GPU VRAM allocation (proving unified-memory 48 GiB Thor vs 24 GiB OOM boundaries).
     - `nsys` NVTX timeline markers for roofline utilization analysis.

---

## Why Boltz-2 Is a Perfect Fit for Blackwell Unified-Memory Systems (Thor / DGX Spark)

Unlike 30B+ LLMs (bandwidth-bound on weights), Boltz-2 has **~1B parameters (`~2–4 GiB` BF16 weights)**, while runtime and memory are dominated by **$O(N^2)$ pair representations `z [N, N, 128]`** and **$O(N^3)$ Triangle Multiplicative Updates + Triangle Attention** across **64 Pairformer layers × 4 recycling passes (= 256 Pairformer blocks)** plus **200 static-shape AtomDiffusion steps**:

- **Capacity advantage**: `48.57 GiB` usable unified GPU memory on a `~¥3,500` Thor (`sm_110a`, 14 SMs) runs large multi-chain complexes and affinity heads that OOM on 24 GiB discrete cards.
- **Compute-bound profile**: $O(N^3)$ Pairformer triangle ops have high arithmetic intensity — fusing LayerNorm/Gate/Projection/Einsum/Bias avoids DRAM round-trips and directly saturates Blackwell 5th-gen Tensor Cores (`tcgen05`, `cta_group::2` 2-SM clusters, TMA, TMEM).
- **Ecosystem gap**: Pre-built `PyTorch`/`Triton`/`cuEquivariance` wheels frequently miss native `sm_110a` / `sm_121a` CUBINs or fall back to slow eager PyTorch (`--no_kernels`), leaving **5×–10×** zero-loss headroom on the table.

See [`docs/BOLTZ2_ARCHITECTURE.md`](docs/BOLTZ2_ARCHITECTURE.md) for the full operator-level FLOPs, DRAM traffic, and roofline analysis.

---

## Repository Layout

```text
pico-boltz/
├── README.md                        # Project overview & zero-loss engineering iron laws
├── ROADMAP.md                       # Phased engineering & 3D folding visualization roadmap
├── docs/
│   └── BOLTZ2_ARCHITECTURE.md       # Exact Boltz-2 tensor shapes, O(N^3) hotspots & Blackwell roofline
├── bench/
│   ├── suite/                       # Canonical biological benchmark YAML suite (official Boltz-2 schema)
│   │   ├── 01_small_ligand_affinity.yaml    # Official Boltz-2 example (387aa + Tyrosine + affinity)
│   │   ├── 02_egfr_erlotinib_affinity.yaml  # Human EGFR kinase domain + Erlotinib (anti-cancer drug)
│   │   ├── 03_pdl1_bms202_affinity.yaml     # Human PD-L1 IgV domain + BMS-202 (immuno-oncology)
│   │   ├── 04_glp1r_glp1_complex.yaml       # GLP-1R ECD + GLP-1(7-36) peptide complex
│   │   └── 05_multichain_1200_stress.yaml   # Large multi-chain complex (~1,180 tokens, VRAM stress)
│   ├── run_baseline_profile.py      # Deterministic official Boltz-2 runner + CUDA-event/NVTX profiler + trajectory dumper
│   └── eval_parity.py               # Strict zero-loss scientific & tensor parity gate (RMSD / lDDT / Affinity / Tensors)
├── tests/
│   └── test_eval_parity.py          # Unit tests verifying the scientific parity evaluator itself
└── csrc/                            # (Phase 1+) Pure C++/CUDA Blackwell sm_110a/sm_121a/sm_120 kernels
```

---

## Quick Start (Phase 0: Baseline, Operator Profiling & Parity Gate)

### 1. Verify the Parity Evaluator Locally (CPU-only)
```bash
python3 -m unittest discover -s tests -v
```

### 2. Run Official Boltz-2 Baseline & Operator-Level CUDA Profile (on GPU host)
```bash
# Single benchmark case (deterministic seed, full per-operator timing + peak VRAM + JSON report)
python3 bench/run_baseline_profile.py \
  --yaml bench/suite/02_egfr_erlotinib_affinity.yaml \
  --out-dir results/baseline_official \
  --seed 42 \
  --recycling-steps 3 \
  --sampling-steps 200 \
  --no-kernels          # Compare against --use-kernels where supported

# Optional: capture Nsight Systems timeline with NVTX operator markers
nsys profile -t cuda,nvtx --stats=true -o results/egfr_baseline \
  python3 bench/run_baseline_profile.py \
    --yaml bench/suite/02_egfr_erlotinib_affinity.yaml \
    --out-dir results/baseline_official --seed 42 --nvtx

# Optional: export all 200 intermediate diffusion denoising frames (.cif) for 3D folding visualization
python3 bench/run_baseline_profile.py \
  --yaml bench/suite/02_egfr_erlotinib_affinity.yaml \
  --out-dir results/baseline_official --seed 42 --dump-trajectory
```

### 3. Enforce Zero-Loss Scientific Parity Gate (Candidate vs Official Reference)
```bash
python3 bench/eval_parity.py \
  --ref-dir results/baseline_official/02_egfr_erlotinib_affinity \
  --cand-dir results/candidate_pico/02_egfr_erlotinib_affinity \
  --out-json results/parity_02_egfr.json
```

Exits `0` only if every enabled scientific & numerical gate passes (`PASS`); exits non-zero (`FAIL`) on any structural, affinity, confidence, or tensor drift.

---

## License & Attribution

- `pico-boltz` code is released under the [MIT License](LICENSE).
- Target model architecture and weights follow [Boltz-2 (`jwohlwend/boltz`)](https://github.com/jwohlwend/boltz), released under the MIT License.
