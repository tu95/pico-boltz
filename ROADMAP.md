# `pico-boltz` Roadmap & Backlog

Every phase obeys the **Strict Zero-Loss Scientific Parity Iron Law**: no kernel or runtime change is merged unless `bench/eval_parity.py` passes against official upstream `Boltz-2` under identical seeds and inputs.

---

## Phase 0 — Baseline, Scientific Parity Gate & Operator Profiling *(Current)*
- [x] Create public MIT repository `tu95/pico-boltz`
- [x] Build canonical 5-case biological benchmark suite (`bench/suite/`, spanning `N ≈ 150 → 1,200+` tokens, structure + binding affinity)
- [x] Build strict zero-loss scientific & tensor parity evaluator (`bench/eval_parity.py` + unit tests `tests/test_eval_parity.py`):
  - Kabsch-aligned **All-Atom RMSD**, **Cα RMSD**, **Ligand Heavy-Atom RMSD**
  - **All-Atom & Cα lDDT** (superposition-free local distance difference test, `R0 = 15 Å`, thresholds `0.5/1/2/4 Å`)
  - **Confidence** (`pLDDT`, `pTM`, `ipTM`, `complex_plddt`) MAE & max-abs diff
  - **Binding Affinity** (`affinity_pred_value`, `affinity_probability_binary`) MAE diff
  - **Per-layer tensor** cosine similarity / relative RMS / max-abs diff
- [x] Build deterministic official Boltz-2 runner + fine-grained operator CUDA-event profiler + NVTX markers + 200-step trajectory exporter (`bench/run_baseline_profile.py`)
- [ ] Run Phase 0 baseline & `nsys` operator profile on dedicated Blackwell Thor (`sm_110a`) / GB10 (`sm_121a`) host
- [ ] Publish exact Phase 0 operator flame-breakdown table (ms, % wall time, peak VRAM, achieved TFLOPS / GB/s)

---

## Phase 1 — Blackwell `tcgen05` Zero-Loss Pairformer Triangle Kernels (`csrc/`)
*Target: eliminate the ~70%–80% Pairformer $O(N^3)$ bottleneck and DRAM round-trips while keeping strict `BF16`/`FP32` parity.*
- [ ] **Fused `TriangleMultiplicationOutgoing` & `TriangleMultiplicationIncoming`**:
  - Fuse `LayerNorm -> p_in/g_in -> sigmoid * mask -> BF16/TF32/FP32-accum tcgen05 GEMM (bikd,bjkd / bkid,bkjd) -> LayerNorm -> p_out * sigmoid(g_out)`
  - Eliminate intermediate `[B, N, N, 256]` FP32 cast and multi-pass DRAM traffic
  - Target `sm_110a` (14-SM 7× `cta_group::2` clusters), `sm_121a`, `sm_120`, `sm_100`
- [ ] **Fused `TriangleAttentionStartingNode` & `TriangleAttentionEndingNode`**:
  - Flash/FA3-style `tcgen05` online-softmax attention with fused `tri_bias [H, N, N]` + `mask_bias` + output gate
  - Eliminate explicit `EndingNode` `[N, N, 128]` transpose copies via strided TMA/coalesced tiles
  - Zero-OOM static activation arena (eliminate PyTorch caching-allocator fragmentation)
- [ ] **Fused `Transition` (SwiGLU on `N^2`) & `AttentionPairBias` (Sequence track)**
- [ ] Pass `bench/eval_parity.py` (`0` structural/affinity regression) and publish Phase 1 before/after speedup table

---

## Phase 2 — Static CUDA Graph 200-Step AtomDiffusion & End-to-End C++ Runtime
*Target: crush launch overhead across 200 diffusion steps, ConfidenceModule, and AffinityModule.*
- [ ] Fuse `AtomAttentionEncoder` / `AtomAttentionDecoder` (`32×128` windowed atom attention) + `DiffusionTransformer`
- [ ] Capture the 200-step denoising loop into a single persistent **PDL CUDA Graph** (static shapes, zero Python dispatch overhead)
- [ ] Pure C++/CUDA standalone `pico-boltz` inference binary + optional drop-in PyTorch C++ extension (`pico_boltz_ops`)
- [ ] Integrate local private MSA pipeline (`MMseqs2-GPU` with Blackwell DPX instructions) for 100% offline zero-data-egress deployments

---

## Phase 3 — Visual Showcase, Zero-Jitter 3D Web Workbench & Open-Source Video Pipeline *(Backlog — Approved by `@root`)*
*Goal: make the speedup unmistakably obvious even to non-biologists while giving labs a zero-setup browser workbench.*
- [ ] **200-Step Live Diffusion Folding Visualization**:
  - Export intermediate denoising trajectories (`step_000.cif → step_200.cif`) from both official PyTorch Boltz-2 and `pico-boltz`
  - **Side-by-side split-screen race**: chaotic 3D atomic noise cloud collapsing in real time into folded ribbons + glowing small-molecule drug snapping into the binding pocket (e.g., EGFR + Erlotinib, PD-L1 + BMS-202, GLP-1R), paired with a live millisecond stopwatch, GPU power/VRAM telemetry, and `4090 OOM vs ¥3,500 Thor 48 GiB` contrast
- [ ] **Cinema-Grade Automated Rendering Pipeline (`viz/`)**:
  - **`Blender` + `MolecularNodes`** script: batch-render Nature-cover-grade 4K 60fps ray-traced folding animations from exported `.cif` trajectories
  - **`ChimeraX` / `PyMOL`** script: auto-generate zero-loss structural superposition figures (official reference translucent silver vs `pico-boltz` cyan/gold, showing `RMSD ≈ 0.00 Å` exact overlap)
  - **`nsys` Before/After Flame-Timeline** comparison visuals
- [ ] **Zero-Jitter (`0.000 px`) Private Web Molecular Workbench**:
  - Reuse `pico-thor v0.14.0` zero-jitter single-port C++20 Web Console + API key/security hardening
  - Embed open-source **`Mol*` (Molstar)** WebGL 3D viewer for live browser-native folding playback, binding-pocket inspection, hydrogen-bond visualization, and batch affinity ranking
