# tt-1-Base v0.9 — Literature Review & Mathematical Synthesis (GDN Lineage)

This document catalogs the complete 2024–2026 primary-source literature surveyed to design **`tt-1-Base v0.9` (`stable_gdn2_3d`)**, mapping each paper's core equation, empirical discovery, and failure mode directly to our implementation in `tt1_base/stable_gdn2.py`.

---

## 1. Complete Reference Bibliography (Chronological Lineage)

1. **DeltaNet** — Yang, S., Wang, B., Zhang, Y., Shen, Y., & Kim, Y. (2024). *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*. NeurIPS 2024 (`arXiv:2406.06484`).
   - **Core Contribution**: Replaces additive linear attention ($S_t = S_{t-1} + k_t v_t^\top$) with rank-1 error-correcting delta updates $S_t = (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ solved via chunkwise WY triangular systems.
2. **Gated DeltaNet (GDN)** — Yang, S., Kautz, J., & Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025 (`arXiv:2412.06464`).
   - **Core Contribution**: Adds a data-dependent scalar decay gate $\alpha_t \in (0, 1]$ before the delta correction: $S_t = \alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$. Combines global forgetting with targeted key-value overwriting.
3. **MoM: Mixture-of-Memories** — Du, J., Sun, W., Cheng, Y., et al. (2025/2026). *MoM: Linear Sequence Modeling with Mixture-of-Memories*. ICLR 2026 (`arXiv:2502.13685`).
   - **Core Contribution**: *"The enemy of memory isn't time; it's other memories."* Routes tokens via Top-$K$ routing to multiple independent linear memory states plus an **always-on shared memory**, drastically cutting memory interference on recall-heavy tasks.
4. **Qwen3-Next** — Qwen Team (Sep 2025). *Qwen3-Next: Towards Ultimate Training & Inference Efficiency*.
   - **Core Contribution**: Production-scale 3:1 hybrid of GDN + Gated Attention, introducing **Zero-Centered RMSNorm**, **Normalized MoE Router Init**, and native MTP.
5. **Kimi Linear / Kimi Delta Attention (KDA)** — Moonshot AI / Kimi Team (Oct 2025). *Kimi Linear: An Expressive, Efficient Attention Architecture* (`arXiv:2510.26692`).
   - **Core Contribution**: Refines scalar decay $\alpha_t$ to **channel-wise diagonal decay** $D_t = \operatorname{Diag}(d_t),\, d_t \in (0, 1]^{d_k}$. First linear hybrid (3:1 KDA+MLA) to surpass full attention under an identical training recipe (`6×` decode speedup at 1M context).
6. **Gated DeltaNet-2 (GDN-2)** — Hatamizadeh, A., Choi, Y., & Kautz, J. (NVIDIA, May 2026). *Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention* (`arXiv:2605.22791`).
   - **Core Contribution**: Decouples the shared scalar $\beta_t$ into independent **channel-wise erase gate** $b_t \in (0, 1)^{d_k}$ and **channel-wise write gate** $w_t \in (0, 1)^{d_v}$:
     $$S_t = [I - k_t (b_t \odot k_t)^\top] D_t S_{t-1} + k_t (w_t \odot v_t)^\top$$
     Outperforms Mamba-2, GDN, KDA, and Mamba-3 on RULER multi-key NIAH & real-world recall.
7. **Qwen3.8-Next Architecture Design** — Qwen Team (Aug 31, 2026). *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability* (`arXiv:2608.30320`).
   - **Core Contribution**: Replaces GDN's unbounded SiLU output gate with a **Bounded Sigmoid Output Gate** $o_t = W_o [\sigma(W_z x_t) \odot \text{ZeroCenteredRMSNorm}(y_t)]$, eliminating Massive Activations and achieving zero loss spikes at `4×` optimal LR without explicit clipping.
8. **Complex KDA (CKDA)** — Siems, J., et al. (Freiburg / MSR / Tübingen / EPFL, Sep 21, 2026). *Understanding and Enhancing the Expressivity of Kimi Delta Attention* (`arXiv:2609.24797`).
   - **Core Contribution**: Proves that scalar or nonnegative decay gates yield only real spectra (cannot rotate / cannot count). Allowing **signed channel-wise decay $d_t \in [-1, 1]^{d_k}$** together with **Householder-range $\beta_t \in [0, 2]$** turns a single rank-1 DPLR update into `mirror × mirror = planar rotation` (complex conjugate eigenvalues $\pm i$), tracking $S_3, S_4, A_5$ in a single layer while remaining strictly non-expansive.
9. **FG2-GDN** — Sun, P., Hu, Y., Tan, J., et al. (Meituan, EMNLP Oct 2026). *FG2-GDN: Enhancing Long-Context Gated Delta Networks with Doubly Fine-Grained Control*.
   - **Core Contribution**: Independently confirms that per-coordinate fine-grained writing control significantly improves RULER & LongBench recall with `< 5%` throughput overhead.
10. **State-Dependent Gating at Chunk Boundaries (SDG)** — (Nov 2026, `arXiv:2611.26637`).
    - **Core Contribution**: Computes element-wise boundary decay gates from the memory change $\Delta S$ over each chunk, restoring **closed-loop state awareness** without breaking intra-chunk parallelism.
11. **Stable Gated DeltaNet-2 (Stable GDN-2)** — Zhang, X., Hao, X., Liu, Z., Zhou, L., Su, J., et al. (MemTensor / USTC / HKUST / SUSTech / SJTU, Nov 25, 2026). *Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability* (`arXiv:2611.34051`).
    - **Core Contribution**: Proves (Theorem 3.1 & Corollary 3.2) that GDN-2's asymmetric erase matrix $A_t = I - k_t (b_t \odot k_t)^\top$ has shear $\gamma > 0 \implies \|A_t\|_2 > 1$, causing exponential state explosion (`> 10^36`, 3/8 pretraining crashes) even with zero writes. Fixes it via **Symmetric Erasure** $u_t = \sqrt{b_t} \odot k_t \implies A_t^{\text{sym}} = I - u_t u_t^\top$ (`||A_t^{sym}||_2 <= 1`) + **Decay-Regulated Residual Writing** $r_t = \sqrt{1 - d_t^2} \odot (k_t - u_t)$, proving an $O(\sqrt{T})$ norm bound and lifting 128K RULER by `+6.80` points with zero training crashes.

---

## 2. How `tt-1-Base v0.9` Unifies All 11 Papers (Without Any Full Attention!)

While production hybrids (Qwen3-Next, Qwen3.8-Next, Kimi Linear) still retain 25% full/sparse Softmax Attention layers (`O(N)` KV cache), `tt-1-Base v0.9` achieves **100% attention-free `O(1)` memory** by fusing:

1. **Provably Non-Expansive Stable GDN-2 + CKDA Rotation**:
   $$u_t = \sqrt{b_t} \odot k_t, \quad r_t = \sqrt{1 - d_t^2} \odot (k_t - \min(\sqrt{b_t}, 1) \odot k_t), \quad z_t = w_t \odot v_t$$
   $$S_t = (I - u_t u_t^\top)\operatorname{Diag}(d_t) S_{t-1} + (u_t + r_t) z_t^\top, \quad o_t = q_t^\top S_t$$
   Even with **signed decay $d_t \in [-1, 1]^{d_k}$** and **Householder erase $b_t \in [0, 2]^{d_k}$**, because $\|k_t\|_2 = 1 \implies \|u_t\|_2^2 \le 2$, the symmetric operator $A_t^{\text{sym}} = I - u_t u_t^\top$ has eigenvalues in $[-1, 1]$, guaranteeing **$\|A_t^{\text{sym}}\|_2 \le 1$ and $\|A_t^{\text{sym}} D_t\|_2 \le 1$ strictly!**
2. **Exact Division-Free Chunkwise Parallel WY Solver + FP32 State Accumulation**:
   Replaces unstable $u_i / \gamma_i$ divisions with exact bounded cumulative decay tensors $\Gamma_{i,j,c} = \prod_{m=j+1}^i d_{m,c} \in [-1, 1]$, supporting signed decay, near-zero decay, and FP32 state accumulation over millions of steps.
3. **Closed-Loop Chunk-Boundary SDG (`arXiv:2611.26637`)**:
   Applies $g_{\text{sdg}} = 1 - \sigma(w_{\text{sdg}} \eta + b_{\text{sdg}}) \tanh(\eta) \in (0, 1]$ from chunk memory delta $\eta = \operatorname{mean}_j((\Delta S)^2)$ — exact `1.0` (`0.00e+00` drift) on dormant slices!
4. **Block-Sparse 3D Dormant-Zero-Decay + MoM Shared Memory + Pinned Goal + 0-VRAM Book-Flipper**:
   Combines $M$ Aux-Loss-Free Top-$K$ routed slices (`0.00%` dormant decay) + 1 MoM always-on shared slice + pinned `SYSTEM/GOAL` slot + Qwen3.8-Next `ZeroCenteredRMSNorm` & bounded sigmoid output gate + Zero-VRAM `EpisodicArchive`.
