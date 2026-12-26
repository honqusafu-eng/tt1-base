# tt-1-Base (v1.0-ROCm)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Zero Attention](https://img.shields.io/badge/Attention-0%25_KV--Cache--Free-brightgreen.svg)]()
[![Zero Distillation](https://img.shields.io/badge/Training-100%25_Pure_From--Scratch-orange.svg)]()

**An Attention-Free, KV-Cache-Free, Pure From-Scratch (Zero Distillation), Multi-Head Block-Sparse 3D Stable GDN-2 & Looped-Depth Architecture for Ultra-Long-Context Persistent Agents.**

`tt-1-Base` completely removes Softmax Attention and growing KV caches in favor of a **triple-sparse, strictly non-expansive recurrent state architecture** designed for infinite $O(1)$-memory streaming, looped latent reasoning, constant-FLOP morphogenetic growth, and zero-forgetting continual evolution — ready for NVIDIA CUDA, AMD ROCm 7.2 (MI300X), and TPU XLA scaling.

- **Literature Review**: [`REFERENCES_V09.md`](REFERENCES_V09.md) — 2024–2026 primary-source synthesis (11 papers)
- **Research Proposal**: [`GRANT_PROPOSAL.md`](GRANT_PROPOSAL.md) — Compute scaling roadmap & architecture differentiation
- **ModelScope 3-Tier Runbook**: [`modelscope/README_MODELSCOPE.md`](modelscope/README_MODELSCOPE.md) — Free CPU + NVIDIA 24G + AMD MI300X 192G zero-waste workflow

---

## Core Architectural Innovations (v1.0-ROCm)

1. **Multi-Head Block-Sparse 3D Stable GDN-2 + CKDA + SDG** ($\mathcal{T} \in \mathbb{R}^{M \times H \times d_k \times d_v}$, [`tt1_base/stable_gdn2.py`](tt1_base/stable_gdn2.py)):
   - **Provably Non-Expansive Symmetric Erasure** (*Stable GDN-2*): Decouples per-channel erasure $b_t$ and decay-regulated residual writing $w_t$ while preserving strict operator norm bound $\|A_t^{\text{sym}} D_t\|_2 \le 1$ (eliminating exponential zero-write shear blow-up).
   - **Signed Channel-Wise Decay + Householder Range** (*Complex KDA*): $d_t \in [-1, 1]^{d_k}$ and $b_t \in [0, 2]^{d_k}$ unlock single-step planar $\pm i$ rotations for exact state tracking.
   - **Mixture-of-Memories (MoM) + TRUE Sparse Token Packing (`--pack_sparse`)**: Always-on shared memory slice + $M$ routed 3D brain regions with Aux-Loss-Free balancing and exact **`0.00%` dormant decay**. Token packing projects and scans *only* the $K/M$ routed tokens per region (`-75%` to `-93.75%` state GEMMs, verified `< 4e-7` exact equivalence).
   - **Hardware-Portable Fused Solver ([`tt1_base/triton_gdn2.py`](tt1_base/triton_gdn2.py))**: Parallel-all-chunks WY preparation + **exact Divide-and-Conquer 2×2 Block Triangular Inverse** (`inv_unit_lower_tri`, pure batched matmuls, **zero `cuSOLVER`/`rocSOLVER` calls**, `0.00e+00` error even on worst-case collinear Householder $b=2$) + universal CUDA/ROCm `@triton.jit` SRAM forward/backward kernels (`--use_triton`, zero 4D HBM `Gamma` materialization).
   - **Chunk-Boundary SDG** + **Zero-Centered RMSNorm & Bounded Output Gating**.
2. **Dual-MoE Sparsity + Loop Curriculum + Entropy Early-Exit** ([`tt1_base/model.py`](tt1_base/model.py), [`tt1_base/layers.py`](tt1_base/layers.py)):
   - Shared + Fine-Grained Routed SwiGLU MoE (`SparseSwiGLU`, single-sort contiguous dispatch) paired with sparse 3D state regions (`~19%` active params at `1.55B` scale).
   - **Loop Curriculum**: Trains at `1 loop` early for max knowledge throughput (`--loop_curriculum_frac 0.5`), then smoothly unlocks `2–3` looped reasoning passes through progressive residual gates (`3.02×` lower transition shock, **0 extra KV bytes**).
3. **Native `O(1)` Persistent Agent Runtime** ([`tt1_base/persistent.py`](tt1_base/persistent.py), [`tt1_base/archive.py`](tt1_base/archive.py)):
   - Non-decaying pinned `SYSTEM/GOAL` slot (native isolation against indirect prompt injection), live `steer()`, Surprise-Driven MoD `TOOL_OBS` log sifting (`50%` skip), sub-millisecond KB-scale `snapshot()`/`rollback()`, zero-GPU-VRAM `EpisodicArchive`, and `0.00e+00` cross-tenant privacy isolation.
4. **Morphogenetic Growth & Causal Bayesian Sleep** ([`tt1_base/growth.py`](tt1_base/growth.py), [`tt1_base/sleep.py`](tt1_base/sleep.py)):
   - Constant-FLOP sprouting of new 3D brain slices & FFN experts (`0.00e+00` forward disruption); offline sleep consolidation into `CausalBayesianSpecialist` modules (`+0.00013` nats untouched old-domain drift).
5. **Production Memory & Training Efficiency Suite**:
   - Checkpointed Chunked Linear Cross-Entropy (`-90%` logits VRAM), buffer-exact multi-loop Activation Checkpointing (`0.00e+00` loss/grad/buffer drift), `O(1)`-VRAM TBPTT long-context annealing (`--tbptt_segments`), native non-emulated BF16/FP16 detection, BF16 Newton-Schulz Muon + Fused AdamW, and lossless optimizer/RNG `--resume`.

---

## Verified Experimental Results

All comparisons are strictly controlled, pure from-scratch (zero distillation) runs against a matched `ModernTransformer` (`Pre-RMSNorm + RoPE + QK-Norm + GQA + SwiGLU`) using identical tokenizers, data streams, and `MuonAdamW`.

### 1. Mathematical Exactness, Stability & Unit Verification (CPU Suite — All Passing)

| Verification Suite | Key Verified Result |
| :--- | :--- |
| **`verify_v10_rocm.py`** | Block inverse adversarial Householder `b=2` error **`0.00e+00`**; Triton SRAM mirror (`d=0.0`) fwd **`2.98e-08`** / bwd **`1.49e-08`**; parallel-all-chunks 9-grad max diff **`1.86e-09`**; Multi-Head `H=4` Token Packing logit **`3.84e-07`** / grad **`1.55e-06`** / dormancy **`0.00e+00`** / sprout **`0.00e+00`**; Packed+Ckpt exact **`0.00e+00`** loss/grad/buffer drift |
| **`verify_v09_stable_gdn2.py`** | Zero-write shear stress: standard asymmetric GDN-2 explodes to `inf` at `t=400`, while **Stable GDN-2 stays `1.0000 -> 1.0000` over 5,000 steps**; Dual-Scope Variable Binding (`1× -> 4× -> 8×` gap): **`tt-1 v0.9`: `99.2% -> 96.9% -> 95.3%`** vs `ModernTransformer`: `100.0% -> 14.8% -> 6.2%`; TinyShakespeare `4×` extrap (`512`): **`tt-1 v0.9` PPL `6.70`** vs `ModernTransformer` `8.01` (`-32%` fewer active params) |
| **`verify_v08_persistent.py`** | Loop `1->3` progressive gate shock reduction **`3.02×`**; `PersistentRunner` stall rollback **`0.67 ms`** in constant `O(1)` KB state, `50.0%` `TOOL_OBS` skip, **`0.00e+00`** cross-tenant leakage |
| **`verify_v06_fixes.py`** | **1,000,000 continuous tokens** streamed at constant `10.6 KB` state (`0` KV bytes); Causal Bayesian Sleep new-domain PPL `20.97 -> 1.09` with `+0.00013` nats untouched old-domain drift; `EpisodicArchive` `3/3` needle recall over `1M` chars in `1.4 ms` at `0 MB` GPU VRAM |

### 2. First Real GPU Controlled Run — Colab Tesla T4 (`TinyStories`, `nano_t4`, Step 400 / `6.55M` tokens)

Matched `~29M` pure from-scratch run (`50K` GPT-2 BPE, `seq_len=512`, `0` NaN, `0` OOM, pre-clip grad norm `0.45–0.67`; note: early v0.9 codebase prior to v1.0 Token Packing & Triton SRAM acceleration, evaluated at Loop `L=1` before Loop Curriculum unlock at step 601):

| Model | Params (Total / Active) | Val PPL @ `512` (`1×`) | Extrap PPL @ `2,048` (`4×`) | Length-Extrap Behavior |
| :--- | :---: | :---: | :---: | :--- |
| `ModernTransformer` (6L, RoPE+GQA+QK-Norm) | `28.74M` / `28.74M` | `9.69` | `10.75` | Degrades **`+10.6%`** at `4×` |
| `tt-1-Base v0.7` (Scalar 3D GDN) | `28.92M` / `24.50M` | `11.40` | `11.12` | Stable at `4×` |
| **`tt-1-Base v0.9` (3D Stable GDN-2 + CKDA + SDG)** | `29.58M` / `24.90M` | **`10.42`** (`-8.6%` vs v0.7) | **`9.95`** (**`-7.4%`** vs TF) | **Improves** at `4×` in `O(1)` memory |

*Ongoing Scaling Validation*: `v1.0-ROCm` GPU Triton kernel roofline + `50M → 150M → 0.5B` Scaling Law curves and flagship `1.55B` (`291M` active) pretraining on NVIDIA 24GB & AMD MI300X 192GB are next in progress (see [`modelscope/README_MODELSCOPE.md`](modelscope/README_MODELSCOPE.md)).

---

## Quickstart & Reproducibility

```bash
pip install -r requirements.txt

# 1. Verify v1.0-ROCm Multi-Head + Token Packing + BlockInv + Triton mirror + TBPTT + ckpt:
python benchmarks/verify_v10_rocm.py

# 2. Verify v0.9 Stable GDN-2 anti-explosion, exactness, and variable binding:
python benchmarks/verify_v09_stable_gdn2.py

# 3. Verify v0.8 PersistentRunner, rollback, and multi-tenant isolation:
python benchmarks/verify_v08_persistent.py

# 4. On NVIDIA CUDA or AMD MI300X (ROCm 7.2): 5-min GPU Triton kernel correctness & throughput audit:
python modelscope/bench_gpu_kernel.py
```

### Training Launch (Single GPU — NVIDIA / AMD MI300X)

```bash
# Train 64K bilingual+code BPE tokenizer (fits exact uint16) & shard FineWeb-Edu on CPU:
python modelscope/train_bpe_tokenizer.py --out ./tt1_data/tt1_bpe_64k.json --vocab_size 65536
python modelscope/prepare_data_cpu.py --dataset fineweb_edu --tokenizer ./tt1_data/tt1_bpe_64k.json --max_tokens 1000000000 --out_dir ./tt1_data/fineweb_1b

# Controlled Scaling Law vs ModernTransformer (presets: nv24g_50m, nv24g_150m, mi300x_0.5b, mi300x_1.2b, mi300x_3b):
python modelscope/train_mi300x.py \
  --preset mi300x_0.5b --data_dir ./tt1_data/fineweb_1b \
  --arch both --pack_sparse --use_triton --grad_checkpoint --compile \
  --steps 8000 --eval_every 500 --resume --save_dir ./tt1_runs
```

---

## Repository Structure

```text
tt1-base/
├── tt1_base/
│   ├── config.py          # TT1Config, RoleID phase isolation, v1.0-ROCm flags
│   ├── stable_gdn2.py     # Multi-Head Block-Sparse 3D Stable GDN-2 + CKDA + SDG + Token Packing
│   ├── triton_gdn2.py     # Exact Divide-and-Conquer Block Inverse + CUDA/ROCm Triton SRAM kernels
│   ├── layers.py          # MultiScaleCausalConv, SparseSwiGLU (MoE), CausalBayesianSpecialist
│   ├── model.py           # TT1Block, TT1Model, Loop Curriculum, Chunked CE, Buffer-Exact Checkpointing
│   ├── baseline.py        # Matched ModernTransformer (Pre-RMSNorm + RoPE + QK-Norm + GQA + SwiGLU)
│   ├── optim.py           # BF16 Newton-Schulz Muon + Fused AdamW (MuonAdamW)
│   ├── persistent.py      # O(1) PersistentRunner, snapshot()/rollback(), live steering
│   ├── growth.py          # Constant-FLOP Morphogenetic BrainGrowthController
│   ├── sleep.py           # Zero-forgetting SleepConsolidator
│   └── archive.py         # Zero-GPU-VRAM EpisodicArchive book-flipper
├── modelscope/            # 3-Tier CPU / NVIDIA 24G / AMD MI300X (ROCm 7.2) training & benchmark suite
├── colab/                 # Google Colab notebook & matched training harness
├── benchmarks/            # Full reproducible verification suites (v0.6 -> v1.0-ROCm)
├── REFERENCES_V09.md      # 2024–2026 primary-source literature synthesis
└── GRANT_PROPOSAL.md      # Research compute grant proposal & scaling roadmap
```

---

## License & Acknowledgments

Released under the [Apache License 2.0](LICENSE). All code, architecture designs, kernels, logs, and future checkpoints are developed 100% from scratch without teacher distillation.
