from dataclasses import dataclass
from enum import IntEnum
from typing import Tuple


class RoleID(IntEnum):
    """Agent trajectory phase/role tags controlling four-track state isolation & write protection."""
    SYSTEM = 0     # Pinned non-decaying rule/schema track (write to pinned memory, read-only afterward)
    GOAL = 1       # Pinned active task objective track
    THOUGHT = 2    # High-depth implicit reasoning gear (deeper loops, verified plasticity allowed)
    TOOL_CALL = 3  # Fast low-depth structured action gear (crisp syntax output)
    TOOL_OBS = 4   # Noisy tool output: high MoD log-sifter skip + STRICT fast-weight write protection!


@dataclass
class TT1Config:
    """Configuration for tt-1-Base (v0.5-Agent-Eco)."""

    vocab_size: int = 256
    d_model: int = 128

    # Multi-scale local causal convolution field
    conv_kernels: Tuple[int, ...] = (3, 7, 5)
    conv_dilations: Tuple[int, ...] = (1, 1, 4)

    # Sparse Brain-Region State Field (unrouted regions sleep with ZERO decay!)
    state_mode: str = "1d"         # "1d" | "block_sparse_3d" (v0.7 GDN) | "stable_gdn2_3d" (v0.9 Stable GDN-2 + CKDA + SDG)
    n_state_regions: int = 6       # Total state brain regions M (can sprout new regions!)
    top_k_state: int = 2           # Active state regions per token (constant compute even as M grows!)
    d_state_per_region: int = 32   # 1D channels per state brain region (used when state_mode == "1d")
    delta_d_k: int = 32            # 2D matrix cue dim per region (used for 3D modes)
    delta_d_v: int = 32            # 2D matrix value dim per region (used for 3D modes)
    delta_chunk_size: int = 16     # Intra-chunk parallel block size for division-free WY Delta scan
    gdn2_signed_decay: bool = True         # v0.9 CKDA signed channel-wise decay d_t in [-1, 1] (planar rotations!)
    gdn2_householder_erase: bool = True    # v0.9 Householder erase b_t in [0, 2] with ||I - u u^T||_2 <= 1
    gdn2_use_sdg: bool = True              # v0.9 Chunk-boundary State-Dependent Gating (closed-loop state feedback)
    gdn2_use_shared_region: bool = True    # v0.9 MoM always-on shared 2D memory alongside Top-K dormant slices
    d_pinned: int = 32             # Dedicated non-decaying pinned state for SYSTEM/GOAL schemas
    gate_rank: int = 16            # Low-rank bottleneck for decay/write/sign gates (cuts ~80% gate FLOPs)
    min_timescale: float = 3.0
    max_timescale: float = 4096.0
    allow_signed_decay: bool = True
    use_surprise_gate: bool = True

    # Sparse SwiGLU FFN (1 shared expert + E fine-grained routed experts)
    n_ffn_experts: int = 6         # Total routed FFN experts E (can sprout new experts!)
    top_k_ffn: int = 2             # Active routed FFN experts per token
    d_ffn_shared: int = 96         # Shared expert width (universal syntax)
    d_ffn_expert: int = 64         # Per routed expert width

    # Recurrent Core & Dual-Gear Looped Depth
    n_core_layers: int = 2
    n_loops: int = 2               # Default loop depth
    n_loops_thought: int = 3       # Deeper reasoning gear for THOUGHT phase
    n_loops_action: int = 1        # Fast crisp gear for TOOL_CALL phase
    max_loops: int = 4
    use_loop_gates: bool = False   # Per-token progressive residual gate per loop (stabilizes Loop Curriculum!)
    early_exit_entropy: float = 0.0  # >0 enables inference-time entropy early-exit (nats) for confident tokens

    # Surprise-Driven MoD (Observation Sifter skips boring TOOL_OBS log tokens!)
    obs_skip_ratio: float = 0.50   # Fraction of low-surprise TOOL_OBS tokens bypassing heavy core

    # Role-Gated Online Plasticity ("边学边说边练", write-protected on TOOL_OBS)
    fast_rank: int = 8
    use_fast_weights: bool = True
    fast_lr: float = 0.04
    fast_decay: float = 0.02

    # Auxiliary Multi-Token Prediction (t+2 head for denser training gradient)
    use_mtp: bool = True
    mtp_weight: float = 0.15

    # Aux-Loss-Free router load balancing rate (DeepSeek-V3 style dynamic bias)
    router_bias_lr: float = 0.01

    # GPU Memory & Training Efficiency Controls (v0.9.1 / v1.0-ROCm)
    n_state_heads: int = 1                 # Multi-head 3D Stable GDN-2 heads per region (H x d_k x d_v; 1 = v0.9 compat)
    pack_sparse_regions: bool = False      # TRUE sparse token packing: only project & scan K/M routed tokens (-75~93% state FLOPs!)
    use_parallel_chunk_prep: bool = True   # Parallel-all-chunks + exact block triangular inverse (zero rocSOLVER/cuSOLVER!)
    use_triton_gdn2: bool = False          # ROCm 7.2 / CUDA fused SRAM Triton intra-chunk kernel (zero 4D HBM Gamma!)
    grad_checkpointing: bool = False       # Block-level activation checkpointing (~65-75% activation VRAM savings!)
    scan_checkpoint_chunks: bool = False   # Per-chunk scan checkpointing (O(1) chunk VRAM for very long sequences)
    ce_chunk_size: int = 0                 # >0 enables chunked linear cross-entropy when return_logits=False (-90% logits VRAM!)

    tie_embeddings: bool = True
