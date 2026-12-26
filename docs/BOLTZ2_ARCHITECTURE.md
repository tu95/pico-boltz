# Boltz-2 Architecture & Blackwell (`sm_110a` / `sm_121a`) Operator Roofline Analysis

Derived directly from upstream [`jwohlwend/boltz`](https://github.com/jwohlwend/boltz) (`src/boltz/model/models/boltz2.py`, `pairformer.py`, `triangular_mult.py`, `triangular_attention/attention.py`, `diffusionv2.py`, `affinity.py`).

---

## 1. End-to-End Forward Pass Dataflow

Given a biomolecular complex with $N$ tokens (1 token per amino acid / nucleotide residue, 1 token per heavy atom of a small-molecule ligand) and $A$ heavy atoms (typically $A \approx 8\text{–}10 \times N$ for proteins):

| Stage | Upstream Module | Core Tensors & Shapes | Typical Compute Complexity | Key Precision Notes |
| :--- | :--- | :--- | :---: | :--- |
| **1. Input & MSA** | `InputEmbedder`, `RelativePositionEncoder`, `MSAModule` | `s [B, N, 384]`, `z [B, N, N, 128]`, `m [B, S, N, 64]` | $O(S \cdot N^2 + N^3)$ | `InputEmbedder` uses windowed atom attn (`32×128`) |
| **2. Trunk (×4 recycles)** | `PairformerModule` (**64 layers** × `(recycling_steps+1)` = **256 layers**) | `s [B, N, 384]`, `z [B, N, N, 128]` | **$O(N^3)$** | **#1 hotspot (70%–80% of runtime at $N \ge 512$)** |
| **3. Conditioning** | `DiffusionConditioning` | `q, c`, `atom_enc_bias`, `atom_dec_bias`, `token_trans_bias` | $O(N^2 + A)$ | Computed once, reused across all 200 diffusion steps |
| **4. 3D Structure** | `AtomDiffusion.sample()` (**200 denoising steps**) | `r [M, A, 3]` coordinates, windowed atom attn (`32×128`) + token DiT | $O(200 \cdot (A + N^2))$ | Upstream runs under `autocast(enabled=False)` (FP32); static shapes ideal for CUDA Graph |
| **5. Confidence** | `ConfidenceModule` | Pairformer stack + `pLDDT`, `PAE`, `PDE`, `pTM`, `ipTM` | $O(N^3)$ (4 layers) | Uses predicted 3D coords distogram |
| **6. Affinity** *(optional)* | `AffinityModule` (`module1 + module2` ensemble) | Cross-pair masked `z_affinity [B, N, N, 128]` -> Pairformer + MLP | $O(N^3)$ | Predicts binding prob + $\log_{10}(\text{IC}_{50})$ |

---

## 2. Exact Breakdown of a Single `PairformerLayer` (Executed 256× at `recycling_steps=3`)

For pair dimension $D_z = 128$, sequence dimension $D_s = 384$, pair attention heads $H_z = 4$ ($d_h = 32$), sequence heads $H_s = 16$:

1. **`TriangleMultiplicationOutgoing`** (`triangular_mult.py:39`)
   - `x_in = LayerNorm(z)` `[N, N, 128]`
   - `a, b = chunk(p_in(x_in) * sigmoid(g_in(x_in)) * mask, 2)` — two `[N, N, 128]` projections
   - **Core $O(N^3)$ contraction**: `out[i, j, d] = sum_k a[i, k, d] * b[j, k, d]` — **128 independent `[N, N] @ [N, N]^T` GEMMs** (`2 * 128 * N^3` FLOPs = `256 N^3` FLOPs)
   - `z += p_out(LayerNorm(out)) * sigmoid(g_out(x_in))`
   - **Upstream eager bug/bottleneck**: casts entire `[N, N, 256]` to **FP32** (`2.42 GiB` at $N=1536$!) and performs 8+ separate DRAM passes.
2. **`TriangleMultiplicationIncoming`** (`triangular_mult.py:127`)
   - Identical, with contraction `out[i, j, d] = sum_k a[k, i, d] * b[k, j, d]` (`256 N^3` FLOPs).
3. **`TriangleAttentionStartingNode`** (`triangular_attention/attention.py:33`)
   - `N` independent batched MHAs of sequence length `N`, `H=4`, `d_h=32`, adding shared `tri_bias [4, N, N]` + `mask_bias` (`4 * 4 * 32 * N^3 = 512 N^3` FLOPs for QK+PV).
   - Without custom CUDA kernels, upstream chunks over `chunk_size=128/512` in Python, causing heavy memory & launch overhead.
4. **`TriangleAttentionEndingNode`** (`triangular_attention/attention.py:186`)
   - Explicitly calls `x.transpose(-2, -3)` before attention and `x.transpose(-2, -3)` after — **two full `[N, N, 128]` transpose copies per layer × 256 layers**!
5. **`Transition(z)`** (`128 -> 512 -> 128` SwiGLU on $N^2$ tokens, `3 * 2 * 128 * 512 * N^2 = 393,216 N^2` FLOPs)
6. **Sequence Track**: `LayerNorm(s)` -> `AttentionPairBiasV2(s, z)` -> `Transition(s)` (runs under `autocast(enabled=False)` in FP32, $O(N^2)$ — negligible compared to $O(N^3)$ at large $N$, but launch-heavy at small $N$).

---

## 3. Theoretical FLOPs & Activation Memory vs Sequence Length $N$

For 256 Pairformer layers (4 recycles × 64 layers):

| Tokens $N$ | Pair Tensor `z` (`[N,N,128]` BF16) | Eager FP32 `TriMult` Temp (`[N,N,256]` FP32) | 256-Layer Pairformer $O(N^3)$ FLOPs (`TriMult`+`TriAttn`) | Thor `sm_110a` Ideal Compute Floor (`~95 TFLOPS` BF16 `tcgen05`) |
| ---: | ---: | ---: | ---: | ---: |
| `256` | `16 MiB` | `64 MiB` | `6.6 TFLOPs` | `0.07 s` |
| `512` | `64 MiB` | `256 MiB` | `52.8 TFLOPs` | `0.56 s` |
| `768` | `144 MiB` | `576 MiB` | `178.1 TFLOPs` | `1.88 s` |
| `1,024` | `256 MiB` | `1,024 MiB` | `422.2 TFLOPs` | `4.44 s` |
| `1,536` | `576 MiB` | `2,304 MiB` | `1,425.0 TFLOPs` | `15.00 s` |
| `2,048` | `1,024 MiB` | `4,096 MiB` | `3,377.7 TFLOPs` | `35.55 s` |

*(Contrast with eager PyTorch on 24 GiB cards: `N=1,536` easily takes `70–150+ s` and spikes past `24 GiB` VRAM with affinity enabled. On `48.57 GiB` Thor `sm_110a`, eliminating intermediate FP32/DRAM staging converts Pairformer from memory-bound into a pure `tcgen05` compute kernel!)*

---

## 4. Target Blackwell Hardware Profiles

| Target | Arch | SMs | Usable GPU Mem | Mem BW | `tcgen05` Notes |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **DRIVE / Jetson Thor (`Thor-U`)** | `sm_110a` | `14` (7× 2-SM) | `48.57 GiB` unified | `263 GB/s` | `cta_group::2` 7-cluster persistent waves, `228 KiB` SMEM, `512×128` TMEM, 256-bit `v8.u32` |
| **Jetson AGX Thor (`Thor-X`)** | `sm_110a` | `20` (10× 2-SM) | `128 GiB` unified | `273 GB/s` | Same `sm_110a` PTX, 10-cluster persistent waves |
| **DGX Spark (`GB10`)** | `sm_121a` | `48` | `121 GiB` unified | `271.5 GB/s` | Native `sm_121a` Blackwell Tensor Cores + unified memory |
| **RTX 5090 / PRO 6000** | `sm_120` | `170` / `188` | `32` / `96 GiB` | `1.79 TB/s` | Same Blackwell family kernel portability |
