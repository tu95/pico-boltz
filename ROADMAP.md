# `pico-boltz2` Roadmap & Engineering Status

Every phase obeys the **Strict Zero-Loss Scientific Parity Iron Law**: no kernel or runtime change is merged unless verified by `bench/eval_parity.py` and standalone unit parity suites against official upstream PyTorch `Boltz-2` under identical seeds and inputs.

---

## Phase 0 — Baseline, Scientific Parity Gate & Operator Profiling *(Complete)*
- [x] Create public MIT repository [`tu95/pico-boltz2`](https://github.com/tu95/pico-boltz2)
- [x] Build canonical 5-case biological benchmark suite (`bench/suite/`, spanning `N ≈ 288 → 1,255` tokens, structure + binding affinity)
- [x] Build strict zero-loss scientific & tensor parity evaluator (`bench/eval_parity.py` + `tests/test_eval_parity.py`):
  - Kabsch-aligned **All-Atom RMSD**, **Cα RMSD**, **Ligand Heavy-Atom RMSD** (receptor-aligned & self-aligned)
  - **All-Atom & Cα lDDT** (superposition-free local distance difference test, `R0 = 15 Å`, thresholds `0.5/1/2/4 Å`)
  - **Confidence** (`confidence_score`, `pTM`, `ipTM`, `complex_plddt`, `complex_iplddt`, `complex_pde`) max-abs gates
  - **Binding Affinity** (`affinity_pred_value`, `affinity_probability_binary`, `value1`, `value2`) max-abs gates
  - **Per-layer tensor** cosine similarity / relative RMS / max-abs gates (`s`, `z`, `pdistogram`, `sample_atom_coords`)
- [x] Build deterministic official Boltz-2 runner + fine-grained CUDA-event profiler + NVTX markers + 200-step trajectory exporter (`bench/run_baseline_profile.py`)
- [x] Capture official PyTorch Eager & NVIDIA `cuEquivariance 0.10.0` baselines on Blackwell Thor (`sm_110a`, 58.68 GiB unified memory)

---

## Phase 1 — Knife 1 & Knife 2: Native Blackwell Zero-Loss CUDA Kernels (`csrc/`) *(Complete)*
- [x] **Knife 1 — Exact-FP32 `BF16x6` Diffusion Engine + Persistent CUDA Graph (`csrc/bf16x6_gemm.cuh`, `csrc/diffusion_kernels.cu`, `csrc/flash_attn_pair_bias.cu`)**:
  - Exact 24-bit IEEE-754 FP32 matrix multiplication via pre-packed 3-slice `BF16x6` Tensor Cores (`rel_rms ~ 7.8e-7` vs FP64)
  - All 24 `DiffusionTransformer` layers executed in a single C++/CUDA call (`1-shot` fused `output_projection`, fused AdaLN + inline `BF16x3` split, fused `QKV+G`, exact-FP32 online-softmax Flash-Attention-with-Pair-Bias, fused `SwiGLU-Triple`)
  - Pre-transposed `token_trans_bias` cached via `weakref` across all 200 denoising steps + persistent CUDA Graph capture per `(BM, N, mult)`
  - Exact-FP32 `PicoBF16x6Linear` across 101 `AtomAttentionEncoder` / `AtomAttentionDecoder` / `SingleConditioner` layers
  - **Result**: `2.46×–2.93×` speedup on `DiffusionTransformer` with **`0.000000` 6-decimal affinity parity** (`diff_only` bisection verified)
- [x] **Knife 2 — Native Blackwell `sm_110a` Pairformer Kernels (`csrc/triangle_attention.cu`, `csrc/pairformer_kernels.cu`)**:
  - Hand-written PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Flash-Triangle-Attention (`StartingNode` & `EndingNode`): zero `[N,H,N,D]` permute copies, zero FP32 bias cast, zero `[N,H,N,N]` score allocation, fused `EndingNode` LayerNorm+transpose & epilogue transpose-back (`4.45×–5.71×` vs Eager, **`1.40×–1.60×` faster than NVIDIA official `cuEquivariance 0.10.0`**!)
  - Native FP32-in / TF32-Tensor-Core / FP32-out fused `TriangleMultiplication` (`Outgoing` & `Incoming`, `3.59×–3.85×` vs Eager, eliminating `cuEq` BF16 sidechain/loop drift)
  - Fused `Transition` (`LayerNorm -> [fc1;fc2] -> SiLU*mul -> fc3`)
  - **Result**: Case 02 (`EGFR + Erlotinib`) & Case 03 (`PD-L1 + BMS-202`) achieve **`0.017–0.023 Å` All-Atom RMSD**, **`0.009–0.012 Å` Ligand RMSD**, **`1.0000` lDDT**, **`status: PASS`** (all 14/14 gates)

---

## Phase 2 — Knife 3: Zero-Copy Fast Checkpoint Loader & Persistent Warm Daemon (`pico_boltz2/`) *(Complete)*
- [x] **Knife 3A — Zero-Copy `mmap` + Skip-SciPy-Init Checkpoint Loader (`pico_boltz2/fast_ckpt.py`)**:
  - Root-caused `36.8 s` of upstream `41.5 s` cold load to 472 redundant `scipy.stats.truncnorm.rvs()` CPU calls during `Boltz2.__init__` immediately overwritten by `load_state_dict()`
  - Zero-copy `torch.load(..., mmap=True)` + `assign=True` + safe strict-mode init skip: **`22.32 s → 1.47 s` (`15.2×` faster single ckpt)**, **`41.6 s → 3.0 s` dual ckpt**, verified **`0 / 5,037` bit differences** (`tests/test_fast_ckpt_parity.py`)
- [x] **Knife 3B — Zero-Dependency Persistent Warm Inference Daemon (`pico_boltz2/server.py`) & CLI (`python3 -m pico_boltz2`)**:
  - Stdlib `ThreadingHTTPServer` (`GET /health`, `POST /v1/predict`) keeping patched `struct` + `aff` resident (`3.81 GiB` VRAM, `3.99 s` cold boot)
  - Eliminates `100%` of checkpoint reload (`ckpt_load = 0.0 s`): Case 02 warm end-to-end **`67.4 s`** (`3.29×` vs Eager `221.9 s`, `2.87×` vs NVIDIA `cuEquivariance` `193.2 s`)
- [x] Add `--strict-affinity-parity` option (`0.000000` 6-decimal affinity parity against upstream `boltz2_aff.ckpt`)

---

## Phase 3 — Next-Wave Kernels, Visual Showcase & Zero-Jitter 3D Web Workbench *(Backlog)*
- [ ] **Phase 3A — Kernel Wave 2**:
  - Fuse `AtomAttentionEncoder` / `AtomAttentionDecoder` (`32×128` windowed atom attention) into persistent CUDA Graphs
  - `tcgen05` `cta_group::2` 2-SM TMA `TriangleAttention` & `TriangleMultiplication` for `N >= 1,024` ultra-large complexes
  - Portable `sm_121a` (DGX Spark GB10), `sm_120` (RTX 5090 / PRO 6000), and `sm_100` (B200) pre-tuned builds
- [ ] **Phase 3B — 200-Step Live Diffusion Folding Visualization (`viz/`)**:
  - Side-by-side split-screen folding race (`Official Boltz-2` vs `pico-boltz2` with live stopwatch, VRAM telemetry, and RMSD superposition)
  - Automated `Blender + MolecularNodes` & `ChimeraX / PyMOL` rendering scripts from `--dump-trajectory` `.cif` frames
- [ ] **Phase 3C — Zero-Jitter (`0.000 px`) Private Web Molecular Workbench**:
  - Single-port hardened web console with embedded **`Mol*` (Molstar)** WebGL 3D viewer, live pocket inspection, and batch virtual-screening queue
  - Optional offline local MSA (`MMseqs2-GPU`) for air-gapped pharmaceutical intranets
