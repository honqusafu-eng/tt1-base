# Research Compute Grant Proposal: tt-1-Base (v1.0-ROCm)
**Project Title**: *tt-1-Base: An Attention-Free, Block-Sparse 3D Stable GDN-2 & Native-Persistent Architecture for Ultra-Long-Context Autonomous Agents*
**Target Programs**: Google TPU Research Cloud (TRC) / Lambda Research Grant / Nebius Research Grants / fal Research Grants
**License & Release**: 100% Open Source (Code, Literature Synthesis `REFERENCES_V09.md`, Triton/Pallas Kernels, Scaling Curves, Training Logs, and Pure From-Scratch Checkpoints on GitHub & Hugging Face — Zero Distillation)

---

## 1. Executive Summary
Late-2026 frontier releases crystallized three major trajectories — **Looped Depth** (Z.ai's 754B *GLM-5.4 Loop Transformer*, Nov–Dec 2026), **24-Hour Persistent Agents** (OpenAI's *GPT-6.3 Astra Persistent Mode*, Dec 2026), and **Gated DeltaNet Hybrids** (*Qwen3.8-Next*, *Kimi Linear*, *GDN-2*, and *Stable GDN-2*, Nov 2026) — while exposing the structural penalties of keeping Softmax Attention and KV Caches underneath them:
- **Looping on Transformers collides with KV Cache memory**: Looping 28 layers twice in GLM-5.4 required an intricate Hybrid KV Cache + MLA + DSA + IndexShare patch stack just to stop 1M-context memory from doubling.
- **Persistent Agents on Transformers collide with compounding `O(N)` cost & lossy compaction**: Running a Transformer agent for 8–24 hours burns tens to hundreds of millions of tokens per task, forcing repeated lossy text compaction that drops early constraints and makes dead-end backtracking wildly expensive.
- **Asymmetric GDN-2 collides with long-context state explosion**: Standard GDN-2's non-normal erase operator causes exponential state blow-up (`>10^36`) even with zero new writes, while current hybrids (Qwen3-Next / Kimi Linear) still retain 25% global attention layers (`O(N)` KV cache).

We propose **`tt-1-Base` (v0.9)**, a **100% attention-free, key-value-cache-free, pure from-scratch** neural architecture synthesizing the 2024–2026 GDN lineage (*Stable GDN-2* + *Complex KDA* + *SDG* + *MoM* + *Qwen3.8-Next*) natively for looped latent reasoning, infinite streaming persistence, and continual zero-forgetting evolution:
1. **Block-Sparse 3D Stable GDN-2 + CKDA + SDG ($\mathcal{T} \in \mathbb{R}^{M \times d_k \times d_v}$)**: Combines *Stable GDN-2*'s provably non-expansive symmetric erasure ($A_t^{\text{sym}} = I - u_t u_t^\top$) and decay-regulated residual writing with *Complex KDA*'s signed channel-wise decay ($d_t \in [-1, 1]^{d_k}$) and Householder range ($b_t \in [0, 2]^{d_k}$, preserving $\|A_t^{\text{sym}} D_t\|_2 \le 1$ strictly while unlocking single-step planar $\pm i$ rotations!), *SDG* chunk-boundary closed-loop state feedback, *MoM* always-on shared memory + Aux-Loss-Free Top-$K$ dormant brain slices (**`0.00%` dormant decay**), *Qwen3.8-Next* `ZeroCenteredRMSNorm` + bounded sigmoid output gating, and an exact division-free chunkwise WY solver with FP32 state accumulation.
2. **Loop Curriculum + Per-Token Progressive Residual Gates + Entropy Early-Exit**: Runs `1 loop` early for max knowledge throughput (`--loop_curriculum_frac 0.5`), then smoothly unlocks `2–3 loops` through per-iteration progressive residual gates (`3.02×` lower transition shock, **0 extra KV bytes**). During inference, confident tokens exit early at Loop 1 while uncertain reasoning steps automatically deepen.
3. **Native `O(1)` Persistent Agent Runtime (`PersistentRunner`)**: Non-decaying pinned `SYSTEM/GOAL` memory + live mid-run steering, `TOOL_OBS` Surprise-Driven MoD (skipping 50%+ repetitive log tokens) + anti-poisoning fast-weight lock, Zero-GPU-VRAM `EpisodicArchive` book-flipping, and **sub-millisecond KB-scale `snapshot()` / `rollback()`** for zero-pollution dead-end backtracking and zero-VRAM RL tree search.
4. **Zero-Distillation Morphogenetic Growth & Causal Bayesian Sleep**: Dynamically sprouts new 3D Stable GDN-2 slices (`0.00e+00` forward disruption) at constant active FLOPs, and consolidates verified online experience into permanent `CausalBayesianSpecialist` modules with near-zero forgetting (`+0.00013` nats on strictly untouched holdout validation).
5. **Privacy-Sovereign Multi-Tenant Serving**: Shared frozen public backbone (stateless zero-retention by default, verified `0.00e+00` cross-tenant logit leakage) + optional user-owned encrypted MB-scale memory capsules enabling true **physical 1-click deletion**.

---

## 2. Architectural Differentiation vs. Late-2026 Frontier Models

| Dimension | GLM-5.4 (Nov–Dec 2026) | GPT-6.3 Astra Persistent Mode (Dec 2026) | Qwen3.8-Next / Kimi Linear (2026) | `tt-1-Base` v0.9 (This Proposal) |
| :--- | :--- | :--- | :--- | :--- |
| **Core Sequence Engine** | Transformer + MLA + DSA (`O(N)` KV) | Transformer (`O(N)` KV, 1.05M) | 3:1 GDN/KDA + Full Attention (`25%` KV) | **100% Zero-Attention Block-Sparse 3D Stable GDN-2 + CKDA + SDG (`O(1)`)** + 0-VRAM `EpisodicArchive` |
| **Looped Depth Cost** | Middle 28 layers × 2; needs Hybrid KV Cache | Explicit long-horizon CoT tokens | Unlooped | **Native Loop Curriculum + Progressive Gates; 0 extra KV bytes** + Entropy Early-Exit |
| **24-Hour Persistent Cost** | Prone to marathon thinking bloat | Compounding input bills + lossy compaction | Growing KV from 25% attention layers | **Constant `O(1)` step cost** + pinned `SYSTEM/GOAL` + 50% `TOOL_OBS` MoD skip |
| **Dead-End Backtracking** | Re-prefill / truncation | Context rewrite / restart | Recompute 25% attention KV | **Sub-millisecond KB-scale `snapshot()` / `rollback()`** (`0.67 ms`, zero pollution) |
| **Catastrophic Forgetting** | Cross-stage distillation (7 stages) | Frozen static weights | Frozen static weights | **Pure from-scratch (0 distillation)** via Causal Bayesian Sleep specialists |

---

## 3. Five-Stage Pure From-Scratch Training Pipeline (Zero Distillation)
1. **Stage 1 — Morphogenetic Base Pretraining (Loop Curriculum)**: From-scratch with `MuonAdamW` + MTP on `FineWeb-Edu` / Code / Math. Runs `1 loop` in the first half for max knowledge throughput, while `BrainGrowthController` sprouts 3D slices & FFN experts at constant active FLOPs.
2. **Stage 2 — Long-Context Annealing & Loop Unlocking**: Progressive context scaling (`512 → 4K → 32K → 128K+`) on long repos/docs while smoothly unlocking `2–3 loops` through progressive per-token residual gates.
3. **Stage 3 — Agent-Native Four-Track SFT & Dual-Gear Calibration**: Trains `RoleID` phase isolation (`SYSTEM/GOAL` pinning, `TOOL_OBS` Surprise MoD log-sifting, `THOUGHT` high-loop vs `TOOL_CALL` 1-loop crisp JSON, plus native `<lookup>` book-flipping).
4. **Stage 4 — Meta-Plasticity & Zero-VRAM-Branching Async Agentic RL**: Verifiable sandbox RL (unit tests, math verifiers, terminal tasks) exploiting `<1 ms` KB-scale `snapshot()/rollback()` for cheap multi-branch exploration and anti-stall persistence without context explosion.
5. **Stage 5 — Post-Deployment Privacy-Sovereign Wake-Sleep Evolution**: Optional per-tenant encrypted fast-weight plasticity + offline `SleepConsolidator` neurogenesis specialists gated by untouched holdout verification.

---

## 4. Verified Prototype Results (CPU-Verified Reproducible Suite)
All baselines are strictly controlled pure from-scratch comparisons against `ModernTransformer` (`Pre-RMSNorm + RoPE + QK-Norm + GQA + SwiGLU`) using identical data and `MuonAdamW`:

- **v0.9 Exactness & Anti-Explosion Proof (`benchmarks/verify_v09_stable_gdn2.py`)**:
  - Division-free chunkwise WY parallel solver (signed CKDA decay + Householder erase + SDG + dormancy) matches step-by-step recurrence to **`1.79e-07`** forward and **`3.35e-09`** max gradient error across all 9 gradients (`0` NaNs).
  - Reproduced GDN-2 Corollary 3.2 zero-write shear explosion (`||M_a||_2 = 1.1333` → `2.73e+05 @ t=100` → **`inf @ t=400`**); **v0.9 Stable GDN-2 stayed strictly non-expansive (`init=1.0000 -> peak=1.0000`) across 5,000 worst-case steps**.
  - Verified exact analytical `±i` planar rotation eigenvalues (`|eig|=1.0000`); on Mod-4 state tracking (no conv shortcut), **v0.9 beat v0.7 scalar GDN across every horizon** (`len=24`: **`76.8%` vs `54.4%`**, `2.7×`: **`44.7%` vs `36.7%`**, `5.3×`: **`35.1%` vs `29.9%`**).
  - Exact **`0.00e+00`** dormant 2D-slice drift across 1,000 tokens (with SDG active) and **`0.00e+00`** forward disruption on constant-FLOP slice sprouting (`99.1%` new params dormant).
- **Pure Internal 3D Dual-Scope Variable Binding (Zero External Retrieval, `1× → 4× → 8×` Gap)**:
  - `ModernTransformer` (`136.6K` active): `gap=12`: `100.0%` → `gap=48 (4×)`: `14.8%` → **`gap=96 (8×)`: `6.2%`**.
  - `tt-1-Base v0.7` (`105.2K` active): `78.1%` → `81.2%` → `66.4%`.
  - **`tt-1-Base v0.9 (Stable GDN-2 + CKDA + SDG + MoM)` (`123.4K` active)**: **`99.2%` → `96.9%` → `95.3%`** in strictly `O(1)` memory!
- **Real Text Modeling & 4× Extrapolation (TinyShakespeare, pure from scratch)**:
  - With **32% fewer active parameters** (`408.8K` active vs `599.6K` active Transformer), `tt-1-Base v0.9` outperforms `ModernTransformer` at trained length (`128`: PPL `7.17` vs `7.23`) and widens its lead sharply at `4×` extrapolation (`512`: **PPL `6.68` vs `8.01`**; `v0.7`: `6.50`).
- **1,000,000-Token Streaming, Zero-Forgetting Sleep & 0-VRAM Book-Flipper (`verify_v06_fixes.py`)**:
  - **1,000,000 continuous tokens** streamed on CPU (`181K tok/s`, peak norm `1.86`, constant `10.6 KB` state, `0` KV bytes).
  - Causal Bayesian Sleep: held-out new-domain PPL **`20.97 -> 1.09`** with strictly untouched old-domain drift **`+0.00013` nats** (`100.0%` old-domain hard-skip).
  - `EpisodicArchive`: **`3/3 (100%)`** needle recall over `1,000,189` chars in `1.33–1.47 ms` with **`0.00 MB` GPU VRAM**.
- **v0.8 Loop Gating, Entropy Early-Exit & `PersistentRunner` (`verify_v08_persistent.py`)**:
  - Progressive loop gates cut `1 → 3` unlock logit shock by **`3.02×`**; entropy early-exit ran **`1.00 / 3.00` loops** on confident tokens vs **`3.00 / 3.00`** on uncertain tokens.
  - `PersistentRunner` completed multi-step verified task with **`0.667 ms`** stall rollback, live `GOAL` steering, strictly constant **`69.0 KB` `O(1)` state**, `50.0%` `TOOL_OBS` skip, and **`0.00e+00`** cross-tenant User-B logit leakage.
- **First Real GPU Controlled Run — Colab Tesla T4 (`TinyStories`, `nano_t4`, Step 400 / `6.55M` tokens, `0` NaN / `0` OOM)**:
  - `tt-1-Base v0.9` (`29.58M` total / `24.90M` active, `L=1` pre-curriculum unlock) achieved `512` Val PPL **`10.42`** (`-8.6%` vs `v0.7` `11.40`) and `2,048` (`4×`) Extrap PPL **`9.95`** — beating matched `ModernTransformer` (`28.74M`, `9.69` → `10.75`, `+10.6%` degradation) by **`-7.4%`** at `4×` extrapolation in strictly `O(1)` memory.
- **v1.0-ROCm Systems Readiness (`benchmarks/verify_v10_rocm.py` — All Passing)**:
  - Added Multi-Head 3D Stable GDN-2 (`H x d_k x d_v`), **TRUE Sparse Token Packing** (`-75%` to `-93.75%` state GEMMs, logit diff `3.84e-07`), **exact Divide-and-Conquer 2×2 Block Inverse** (`0.00e+00` error even on worst-case `b=2` Householder, **zero triangular-solver calls — natively friendly to TPU MXU BF16 systolic arrays**), universal CUDA/ROCm `@triton.jit` SRAM kernels, chunked linear cross-entropy (`-90%` logits VRAM), buffer-exact multi-loop activation checkpointing (`0.00e+00` drift), and `O(1)`-VRAM TBPTT long-context annealing.

---

## 5. Compute Request & Frontier Scaling Economics

### Immediate Grant Request (Phased Open-Science Milestones)
- **Phase 0 (Self-Funded on Colab Ultra + ModelScope NVIDIA 24GB & 100h AMD MI300X 192GB)**: `50M → 150M → 0.5B` controlled scaling curves vs `ModernTransformer` and flagship `1.55B` (`291M` active) over-training + `TBPTT` long-context annealing (`16K+`).
- **Phase 1 (Requested Grant Milestone 1 — 30-Day TPU Pod Allocation, e.g., `TPU v5e-16..64` / `v6e-16..32`)**: Port pure-matmul chunkwise Stable GDN-2 to `PyTorch/XLA` & `JAX/Pallas`; train **`tt-1-Base-3B` / `7B`** (`~7.47B` total / `~1.72B` active) on `200B+` tokens of `FineWeb-Edu` + open code + `FineMath` + long-context repos; release all weights, XLA/Pallas kernels, logs, and benchmarks (HellaSwag, ARC, PIQA, GSM8K, BABILong, Tool-Use Persistence).
- **Phase 2 (Requested Grant Milestone 2 — Scale-Up Continuation)**: Extend scaling laws to **`tt-1-Base-30B`** (`~3.5B` active) on `1T` tokens against matched sparse-attention Transformers.

### Projected Frontier Scaling Economics (`H100 FP8` Equivalent, `~40% MFU`)
Because `tt-1-Base` combines fine-grained sparse routing (`~10%–12%` active params), Loop Curriculum (`1 loop` early), and zero quadratic attention tax, total pretraining compute scales **11×–43× cheaper** than matched-parameter Dense Transformers:

| Target Scale (Total / Active) | Training Tokens | Dense Transformer Baseline (H100-h) | `tt-1-Base` Std (H100-h / Est. Cloud) | `tt-1-Base` Eco w/ Growth + Loop Curriculum (H100-h / Est. Cloud) | Minimum Practical Cluster |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **30B** (`~3.5B` active) | `1T` | `~90,000 h` | `~7,670 h` (`~$17.6K`) | **`~3,190 h`** (`~$7.3K`) | `8× H100` or `TPU v6e-16` |
| **80B** (`~8.0B` active) | `2T` | `~480,000 h` | `~31,940 h` (`~$73.5K`) | **`~14,060 h`** (`~$32.3K`) | `16× H100` or `TPU v6e-32` |
| **300B** (`~24B` active) | `5T` | `~4,500,000 h` | `~223,610 h` (`~$514K`) | **`~95,830 h`** (`~$220K`) | `64× H100` or `TPU v5p-128` |

All code, kernels, intermediate checkpoints, scaling laws, and negative results will be released openly under a permissive open-source license to accelerate attention-free continual agent research.
