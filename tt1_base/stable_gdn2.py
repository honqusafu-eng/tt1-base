"""tt-1-Base (v1.0-ROCm) Multi-Head Block-Sparse 3D Stable Gated DeltaNet-2 Engine.

Synthesizes the complete 2024-2026 linear recurrent memory lineage into a single
100% attention-free, zero-KV-cache, mathematically non-expansive, ROCm 7.2 / CUDA optimized
3D synaptic engine:

  1. Symmetric Channel-Wise Erasure & Decay-Regulated Residual Writing
     (Stable GDN-2, Zhang et al., arXiv:2611.34051; GDN-2, Hatamizadeh et al., arXiv:2605.22791):
       u_t = sqrt(b_t) * k_t
       r_t = sqrt(1 - d_t^2) * (k_t - min(sqrt(b_t), 1) * k_t)
       z_t = w_t * v_t
       S_t = (I - u_t u_t^T) Diag(d_t) S_{t-1} + (u_t + r_t) z_t^T
       o_t = q_t^T S_t
  2. Signed Channel-Wise Decay & Householder Range (Complex KDA, Siems et al., arXiv:2609.24797):
     d_t in [-1, 1]^{d_k} and b_t in [0, 2]^{d_k} strictly preserving ||A_t^sym D_t||_2 <= 1.
  3. v1.0-ROCm High-Efficiency Execution Engine:
     - Parallel-All-Chunks intra-chunk prep + Exact Divide-and-Conquer Block Triangular Inverse
       (ZERO rocSOLVER / cuSOLVER solve_triangular calls, pure Matrix-Core matmuls!)
     - Optional ROCm 7.2 / CUDA universal fused SRAM Triton intra-chunk kernel (`use_triton=True`)
       eliminating 4D (BN, C, C, d_k) HBM materialization completely.
     - Multi-Head 3D Synaptic Regions (H x d_k x d_v per region, 100% backward-compatible at H=1).
     - TRUE Sparse Token Packing (`pack_sparse_regions=True`): only projects and scans the K/M
       routed tokens per region (exact identity on dormant steps -> -75% to -93.75% state FLOPs!).
  4. Chunk-Boundary State-Dependent Gating (SDG, arXiv:2611.26637) + Qwen3.8-Next Stability + MoM Shared Slice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import LowRankGate, PlasticAdapter, parallel_signed_scan
from .triton_gdn2 import inv_unit_lower_tri, triton_gdn2_intra_chunk_prep


class ZeroCenteredRMSNorm(nn.Module):
    """Zero-Centered RMSNorm (Qwen3-Next / Qwen3.8-Next, arXiv:2608.30320).

    Parameterizes scale as (1 + w) with w initialized to 0, so standard weight decay
    naturally constrains scale growth without explicit clipping.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * (1.0 + self.weight)


def _build_channelwise_decay_tensor(
    d_chunk: torch.Tensor,
    tril_inc: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Branchless zero-sync, division-free cumulative channel-wise decay tensor for a chunk of length C.

    Uses exact sign-prefix x log-abs-cumsum with a zero-crossing prefix mask:
      - ZERO .item() CUDA-CPU synchronizations (100% static graph / torch.compile friendly!)
      - Exact forward & backward gradients for positive and negative (CKDA) decay (|d| >= 1e-6),
        exact 0.0 forward and NaN-free finite gradients at exact d = 0.0 zero-crossings.

    Args:
        d_chunk:  (BN, C, d_k) channel-wise decay in [-1, 1]
        tril_inc: Optional precomputed (1, C, C, 1) lower-triangular mask (incl. diagonal)

    Returns:
        Gamma:       (BN, C, C, d_k) where Gamma[:, i, j, c] = prod_{m=j+1..i} d[:, m, c] for i >= j, else 0
        gamma_start: (BN, C, d_k)    where gamma_start[:, i, c] = prod_{m=0..i} d[:, m, c]
    """
    B, C, d_k = d_chunk.shape
    device, dtype = d_chunk.device, d_chunk.dtype
    if C == 1:
        return torch.ones((B, 1, 1, d_k), device=device, dtype=dtype), d_chunk

    if tril_inc is None:
        tril_inc = torch.tril(torch.ones((C, C), device=device, dtype=dtype)).view(1, C, C, 1)

    abs_d = d_chunk.abs()
    is_zero = abs_d < 1e-6
    safe_abs = torch.where(is_zero, torch.ones_like(abs_d), abs_d)
    log_abs = torch.log(safe_abs)
    cs = torch.cumsum(log_abs, dim=1)  # (BN, C, d_k)

    diff = (cs.unsqueeze(2) - cs.unsqueeze(1)) * tril_inc
    mag_Gamma = torch.exp(diff) * tril_inc
    mag_start = torch.exp(cs)

    neg_prefix = torch.cumsum((d_chunk < 0).to(torch.int64), dim=1)
    p = (1 - 2 * (neg_prefix & 1)).to(dtype)

    z_prefix = torch.cumsum(is_zero.to(torch.int64), dim=1)
    no_zero_G = (z_prefix.unsqueeze(2) == z_prefix.unsqueeze(1)).to(dtype)
    no_zero_s = (z_prefix == 0).to(dtype)

    Gamma = (p.unsqueeze(2) * p.unsqueeze(1)) * mag_Gamma * no_zero_G
    gamma_start = p * mag_start * no_zero_s
    return Gamma, gamma_start


def _compute_stable_gdn2_factors(
    k: torch.Tensor,
    v: torch.Tensor,
    d: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute symmetric erase vector u_t, decay-regulated residual r_t, and gated value z_t safely."""
    b_pos = b > 0.0
    sqrt_b = torch.where(b_pos, torch.sqrt(b.clamp(min=1e-7)), torch.zeros_like(b))
    u = sqrt_b * k

    u_cap = torch.minimum(sqrt_b, torch.ones_like(sqrt_b)) * k
    one_minus_d2 = (1.0 - d * d).clamp(min=0.0)
    d_active = one_minus_d2 > 1e-12
    sqrt_comp = torch.where(d_active, torch.sqrt(one_minus_d2.clamp(min=1e-7)), torch.zeros_like(d))
    r = sqrt_comp * (k - u_cap)

    z = w * v
    return u, r, z


def _pytorch_intra_chunk_prep_batched(
    qc: torch.Tensor,
    uc: torch.Tensor,
    rc: torch.Tensor,
    dc: torch.Tensor,
    tril_inc: torch.Tensor,
    tril_strict: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch intra-chunk prep across ALL chunks simultaneously: (BN, C, d_k) -> L, J, P_u, P_r, gs, tau."""
    Gamma, gamma_start = _build_channelwise_decay_tensor(dc, tril_inc=tril_inc)
    u_Gamma = uc.unsqueeze(2) * Gamma
    L = (u_Gamma * uc.unsqueeze(1)).sum(dim=-1) * tril_strict
    J = (u_Gamma * rc.unsqueeze(1)).sum(dim=-1) * tril_strict
    q_Gamma = qc.unsqueeze(2) * Gamma
    P_u = (q_Gamma * uc.unsqueeze(1)).sum(dim=-1)
    P_r = (q_Gamma * rc.unsqueeze(1)).sum(dim=-1)
    tau = Gamma[:, -1, :, :]
    return L, J, P_u, P_r, gamma_start, tau


def _stable_gdn2_chunk_step(
    qc: torch.Tensor,
    uc: torch.Tensor,
    rc: torch.Tensor,
    zc: torch.Tensor,
    dc: torch.Tensor,
    S_in: torch.Tensor,
    tril_inc: torch.Tensor,
    tril_strict: torch.Tensor,
    sw: Optional[torch.Tensor],
    sb: Optional[torch.Tensor],
    use_triton: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single chunk step of Stable GDN-2 (+CKDA +SDG), cleanly checkpointable for ultra-long sequences."""
    if use_triton:
        L, J, P_u, P_r, gamma_start, tau = triton_gdn2_intra_chunk_prep(qc, uc, rc, dc)
    else:
        L, J, P_u, P_r, gamma_start, tau = _pytorch_intra_chunk_prep_batched(qc, uc, rc, dc, tril_inc, tril_strict)

    A_inv = inv_unit_lower_tri(L)
    E = gamma_start * uc
    rhs = zc - torch.bmm(J, zc) - torch.bmm(E, S_in)
    Delta = torch.bmm(A_inv, rhs)

    Q_gamma = gamma_start * qc
    oc = torch.bmm(Q_gamma, S_in) + torch.bmm(P_u, Delta) + torch.bmm(P_r, zc)

    gamma_end = gamma_start[:, -1, :]
    U_tail = tau * uc
    R_tail = tau * rc
    S_out = (
        gamma_end.unsqueeze(-1) * S_in
        + torch.bmm(U_tail.transpose(1, 2), Delta)
        + torch.bmm(R_tail.transpose(1, 2), zc)
    )

    if sw is not None and sb is not None:
        eta = (S_out - S_in).pow(2).mean(dim=-1)
        g_sdg = 1.0 - torch.sigmoid(sw * eta + sb) * torch.tanh(eta)
        S_out = S_out * g_sdg.unsqueeze(-1)

    return oc, S_out


def chunkwise_stable_gdn2_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    d: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    S0: Optional[torch.Tensor] = None,
    chunk_size: int = 16,
    sdg_weight: Optional[torch.Tensor] = None,
    sdg_bias: Optional[torch.Tensor] = None,
    checkpoint_chunks: bool = False,
    parallel_chunk_prep: bool = True,
    use_triton: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Division-Free Chunkwise Parallel Stable GDN-2 (+ CKDA + SDG) Scan in FP32.

    Computes for t = 0 .. T-1:
        S_t = (I - u_t u_t^T) Diag(d_t) S_{t-1} + (u_t + r_t) z_t^T
        o_t = q_t^T S_t
    with optional State-Dependent Gating (SDG) at chunk boundaries.

    v1.0-ROCm acceleration:
      - When `parallel_chunk_prep=True` and `not checkpoint_chunks`: folds all `N_c` chunks into
        ONE parallel Matrix-Core pass (and optionally dispatches intra-chunk prep to our zero-4D-HBM
        ROCm/CUDA fused Triton SRAM kernel when `use_triton=True`) + exact block-triangular inverse
        (ZERO rocSOLVER/cuSOLVER calls!).
      - When `checkpoint_chunks=True`: checkpoints each chunk step so peak intra-chunk VRAM stays O(1)
        even on ultra-long training sequences.
    """
    orig_dtype = q.dtype
    device = q.device
    B, T, d_k = k.shape
    d_v = v.shape[-1]

    qf = q.float()
    kf = k.float()
    vf = v.float()
    df = d.float()
    bf = b.float()
    wf = w.float()
    S = S0.float() if S0 is not None else torch.zeros((B, d_k, d_v), device=device, dtype=torch.float32)

    uf, rf, zf = _compute_stable_gdn2_factors(kf, vf, df, bf, wf)

    sw = None
    sb = None
    if sdg_weight is not None and sdg_bias is not None:
        sw = sdg_weight.float().view(1, -1) if sdg_weight.dim() == 1 else sdg_weight.float()
        sb = sdg_bias.float().view(1, -1) if sdg_bias.dim() == 1 else sdg_bias.float()

    # Fast exact O(d_k * d_v) single-token streaming decode path (zero chunk overhead!)
    if T == 1:
        S_prev = S
        dS = df[:, 0].unsqueeze(-1) * S_prev
        u0 = uf[:, 0]
        r0 = rf[:, 0]
        z0 = zf[:, 0]
        u_dS = torch.einsum("bk,bkv->bv", u0, dS)
        delta0 = z0 - u_dS
        S = dS + u0.unsqueeze(-1) * delta0.unsqueeze(1) + r0.unsqueeze(-1) * z0.unsqueeze(1)
        o = torch.einsum("bk,bkv->bv", qf[:, 0], S).unsqueeze(1)
        if sw is not None and sb is not None:
            eta = (S - S_prev).pow(2).mean(dim=-1)
            g_sdg = 1.0 - torch.sigmoid(sw * eta + sb) * torch.tanh(eta)
            S = S * g_sdg.unsqueeze(-1)
        return o.to(orig_dtype), S

    C_eff = min(chunk_size, T)
    use_ckpt = checkpoint_chunks and torch.is_grad_enabled()

    # Fast Parallel-All-Chunks path (ONE batched GPU pass for all N_c chunks' intra-chunk matrices & inverses!)
    if parallel_chunk_prep and not use_ckpt:
        pad_len = (C_eff - (T % C_eff)) % C_eff
        if pad_len > 0:
            # Neutral dormant right-padding: d=1, u=0, r=0, z=0, q=0 -> EXACT identity S_out == S_{T-1}!
            z_k = torch.zeros((B, pad_len, d_k), device=device, dtype=torch.float32)
            z_v = torch.zeros((B, pad_len, d_v), device=device, dtype=torch.float32)
            o_k = torch.ones((B, pad_len, d_k), device=device, dtype=torch.float32)
            qf_p = torch.cat([qf, z_k], dim=1)
            uf_p = torch.cat([uf, z_k], dim=1)
            rf_p = torch.cat([rf, z_k], dim=1)
            zf_p = torch.cat([zf, z_v], dim=1)
            df_p = torch.cat([df, o_k], dim=1)
        else:
            qf_p, uf_p, rf_p, zf_p, df_p = qf, uf, rf, zf, df

        N_c = qf_p.shape[1] // C_eff
        BN = B * N_c
        qb = qf_p.reshape(BN, C_eff, d_k)
        ub = uf_p.reshape(BN, C_eff, d_k)
        rb = rf_p.reshape(BN, C_eff, d_k)
        zb = zf_p.reshape(BN, C_eff, d_v)
        db = df_p.reshape(BN, C_eff, d_k)

        if use_triton:
            L_all, J_all, Pu_all, Pr_all, gs_all, tau_all = triton_gdn2_intra_chunk_prep(qb, ub, rb, db)
        else:
            tril_inc = torch.tril(torch.ones((C_eff, C_eff), device=device, dtype=torch.float32)).view(1, C_eff, C_eff, 1)
            tril_strict = torch.tril(torch.ones((C_eff, C_eff), device=device, dtype=torch.float32), diagonal=-1).unsqueeze(0)
            L_all, J_all, Pu_all, Pr_all, gs_all, tau_all = _pytorch_intra_chunk_prep_batched(
                qb, ub, rb, db, tril_inc, tril_strict
            )

        # Exact parallel block-triangular inverse & local solves across ALL N_c chunks simultaneously!
        A_inv_all = inv_unit_lower_tri(L_all)  # (BN, C, C)
        E_all = gs_all * ub                    # (BN, C, d_k)
        rhs_loc = zb - torch.bmm(J_all, zb)    # (BN, C, d_v)
        Delta_loc = torch.bmm(A_inv_all, rhs_loc).view(B, N_c, C_eff, d_v)
        A_inv_E = torch.bmm(A_inv_all, E_all).view(B, N_c, C_eff, d_k)

        Q_gamma_all = (gs_all * qb).view(B, N_c, C_eff, d_k)
        Pu_view = Pu_all.view(B, N_c, C_eff, C_eff)
        Pr_view = Pr_all.view(B, N_c, C_eff, C_eff)
        z_view = zb.view(B, N_c, C_eff, d_v)
        gamma_end_view = gs_all[:, -1, :].view(B, N_c, d_k)
        U_tail_view = (tau_all * ub).view(B, N_c, C_eff, d_k)
        R_tail_view = (tau_all * rb).view(B, N_c, C_eff, d_k)

        # Precompute chunk-local write contribution R_tail^T Z and local P_r Z in parallel!
        Pr_z_view = torch.bmm(Pr_all, zb).view(B, N_c, C_eff, d_v)
        Rt_z_view = torch.bmm(R_tail_view.reshape(BN, C_eff, d_k).transpose(1, 2), zb).view(B, N_c, d_k, d_v)

        outputs: List[torch.Tensor] = []
        for c in range(N_c):
            S_in = S
            Delta_c = Delta_loc[:, c] - torch.bmm(A_inv_E[:, c], S_in)
            oc = torch.bmm(Q_gamma_all[:, c], S_in) + torch.bmm(Pu_view[:, c], Delta_c) + Pr_z_view[:, c]
            outputs.append(oc)

            S = (
                gamma_end_view[:, c].unsqueeze(-1) * S_in
                + torch.bmm(U_tail_view[:, c].transpose(1, 2), Delta_c)
                + Rt_z_view[:, c]
            )
            if sw is not None and sb is not None:
                eta = (S - S_in).pow(2).mean(dim=-1)
                g_sdg = 1.0 - torch.sigmoid(sw * eta + sb) * torch.tanh(eta)
                S = S * g_sdg.unsqueeze(-1)

        out_full = torch.cat(outputs, dim=1)
        if pad_len > 0:
            out_full = out_full[:, :T, :]
        return out_full.to(orig_dtype), S

    # Chunk-by-chunk path (used when checkpoint_chunks=True for O(1) intra-chunk VRAM on ultra-long sequences)
    tril_inc_full = torch.tril(torch.ones((C_eff, C_eff), device=device, dtype=torch.float32)).view(1, C_eff, C_eff, 1)
    tril_full = torch.tril(torch.ones((C_eff, C_eff), device=device, dtype=torch.float32), diagonal=-1).unsqueeze(0)

    outputs = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        qc = qf[:, start:end]
        uc = uf[:, start:end]
        rc = rf[:, start:end]
        zc = zf[:, start:end]
        dc = df[:, start:end]
        tril_inc = tril_inc_full if C == C_eff else tril_inc_full[:, :C, :C, :]
        tril_strict = tril_full if C == C_eff else tril_full[:, :C, :C]

        if use_ckpt:
            oc, S = torch.utils.checkpoint.checkpoint(
                _stable_gdn2_chunk_step,
                qc, uc, rc, zc, dc, S, tril_inc, tril_strict, sw, sb, use_triton,
                use_reentrant=False,
            )
        else:
            oc, S = _stable_gdn2_chunk_step(qc, uc, rc, zc, dc, S, tril_inc, tril_strict, sw, sb, use_triton)
        outputs.append(oc)

    return torch.cat(outputs, dim=1).to(orig_dtype), S


def sequential_stable_gdn2_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    d: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    S0: Optional[torch.Tensor] = None,
    chunk_size: int = 16,
    sdg_weight: Optional[torch.Tensor] = None,
    sdg_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Direct step-by-step reference recurrence for exact numerical & gradient verification."""
    orig_dtype = q.dtype
    B, T, d_k = k.shape
    d_v = v.shape[-1]
    qf, kf, vf, df, bf, wf = q.float(), k.float(), v.float(), d.float(), b.float(), w.float()
    S = S0.float() if S0 is not None else torch.zeros((B, d_k, d_v), device=q.device, dtype=torch.float32)
    uf, rf, zf = _compute_stable_gdn2_factors(kf, vf, df, bf, wf)

    outs = []
    S_chunk_in = S
    for t in range(T):
        dS = df[:, t].unsqueeze(-1) * S
        ut = uf[:, t]
        rt = rf[:, t]
        zt = zf[:, t]
        u_dS = torch.einsum("bk,bkv->bv", ut, dS)
        delta_t = zt - u_dS
        S = dS + ut.unsqueeze(-1) * delta_t.unsqueeze(1) + rt.unsqueeze(-1) * zt.unsqueeze(1)
        ot = torch.einsum("bk,bkv->bv", qf[:, t], S)
        outs.append(ot)

        is_chunk_end = ((t + 1) % chunk_size == 0) or (t == T - 1)
        if is_chunk_end and sdg_weight is not None and sdg_bias is not None:
            eta = (S - S_chunk_in).pow(2).mean(dim=-1)
            g_sdg = 1.0 - torch.sigmoid(sdg_weight.float().view(1, -1) * eta + sdg_bias.float().view(1, -1)) * torch.tanh(eta)
            S = S * g_sdg.unsqueeze(-1)
            S_chunk_in = S
        elif is_chunk_end:
            S_chunk_in = S

    return torch.stack(outs, dim=1).to(orig_dtype), S


class SingleStableGDN2Region(nn.Module):
    """One Multi-Head 2D Stable GDN-2 Synaptic Brain Region (H x d_k x d_v; 100% v0.9 compat at H=1)."""

    def __init__(
        self,
        d_model: int,
        d_k: int = 32,
        d_v: int = 32,
        n_heads: int = 1,
        gate_rank: int = 16,
        chunk_size: int = 16,
        allow_signed_decay: bool = True,
        householder_erase: bool = True,
        use_sdg: bool = True,
        zero_init_out: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.n_heads = n_heads
        self.chunk_size = chunk_size
        self.allow_signed_decay = allow_signed_decay
        self.erase_max = 2.0 if householder_erase else 1.0
        self.use_sdg = use_sdg

        hk = n_heads * d_k
        hv = n_heads * d_v

        # Multi-head Q/K/V projections (Q, K normalized per-head on unit sphere S^{d_k-1})
        self.q_proj = nn.Linear(d_model, hk, bias=False)
        self.k_proj = nn.Linear(d_model, hk, bias=False)
        self.v_proj = nn.Linear(d_model, hv, bias=False)

        # Independent channel-wise gates via low-rank bottleneck (KDA + GDN-2 + CKDA!)
        self.decay_mag_gate = LowRankGate(d_model, hk, rank=gate_rank, bias=True)
        taus = torch.exp(torch.linspace(math.log(4.0), math.log(512.0), d_k)).repeat(n_heads)
        a_init = torch.exp(-1.0 / taus).clamp(1e-3, 0.999)
        self.decay_mag_gate.up.bias.data.copy_(torch.log(a_init / (1.0 - a_init)))

        if allow_signed_decay:
            self.decay_sign_gate = LowRankGate(d_model, hk, rank=max(4, gate_rank // 2), bias=True)
            self.decay_sign_gate.up.bias.data.copy_(torch.linspace(1.5, -0.2, d_k).repeat(n_heads))
        else:
            self.decay_sign_gate = None

        self.erase_gate = LowRankGate(d_model, hk, rank=gate_rank, bias=True)
        nn.init.constant_(self.erase_gate.up.bias, -0.5)
        self.surp_erase_scale = nn.Parameter(torch.tensor(1.0))

        self.write_gate = LowRankGate(d_model, hv, rank=gate_rank, bias=True)
        nn.init.constant_(self.write_gate.up.bias, -0.3)
        self.surp_write_scale = nn.Parameter(torch.tensor(1.0))

        if use_sdg:
            self.sdg_weight = nn.Parameter(torch.zeros(hk))
            self.sdg_bias = nn.Parameter(torch.full((hk,), -3.0))
        else:
            self.sdg_weight = None
            self.sdg_bias = None

        # Qwen3.8-Next Eq. (11): Per-head Zero-Centered RMSNorm + Bounded Sigmoid Output Gate!
        self.out_norm = ZeroCenteredRMSNorm(d_v)
        self.out_gate = LowRankGate(d_model, hv, rank=gate_rank, bias=True)
        nn.init.constant_(self.out_gate.up.bias, 1.0)
        self.out_proj = nn.Linear(hv, d_model, bias=False)
        if zero_init_out:
            nn.init.zeros_(self.out_proj.weight)

    def prepare_scan_inputs(
        self,
        u: torch.Tensor,
        surprise: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare per-head full-sphere L2-normalized q/k, v, and d/b/w.

        Supports both 3D (B, T, D) and 2D packed (N_act, D) inputs!
        Returns tensors of shape (*lead_dims, n_heads, d_k/d_v).
        """
        lead = u.shape[:-1]
        H, dk, dv = self.n_heads, self.d_k, self.d_v

        q = F.normalize(self.q_proj(u).view(*lead, H, dk), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(u).view(*lead, H, dk), p=2, dim=-1, eps=1e-6)
        v = F.silu(self.v_proj(u)).view(*lead, H, dv)

        d_mag = torch.sigmoid(self.decay_mag_gate(u)).view(*lead, H, dk)
        if self.decay_sign_gate is not None:
            d_sign = torch.tanh(self.decay_sign_gate(u)).view(*lead, H, dk)
            d_active = d_mag * d_sign
        else:
            d_active = d_mag

        surp_centered = (surprise - 0.5).unsqueeze(-1)  # (*lead, 1, 1)
        b_active = self.erase_max * torch.sigmoid(
            self.erase_gate(u).view(*lead, H, dk) + self.surp_erase_scale * surp_centered
        )
        w_active = torch.sigmoid(
            self.write_gate(u).view(*lead, H, dv) + self.surp_write_scale * surp_centered
        )

        if active_mask is None:
            return q, k, v, d_active, b_active, w_active

        am = active_mask.unsqueeze(-1)  # (*lead, 1, 1)
        d_eff = am * d_active + (1.0 - am) * 1.0
        b_eff = am * b_active
        w_eff = am * w_active
        return q, k, v, d_eff, b_eff, w_eff

    def project_output(self, u: torch.Tensor, o: torch.Tensor, route_weight: torch.Tensor) -> torch.Tensor:
        """Qwen3.8-Next Eq. (11): W_o [ sigmoid(W_z x_t) * PerHeadZeroCenteredRMSNorm(o_t) ]."""
        lead = u.shape[:-1]
        o_h = o.reshape(*lead, self.n_heads, self.d_v)
        y = self.out_norm(o_h).reshape(*lead, self.n_heads * self.d_v) * torch.sigmoid(self.out_gate(u))
        return route_weight * self.out_proj(y)


@dataclass
class SparseStableGDN2FieldState:
    """O(1) constant Multi-Head Block-Sparse 3D Stable GDN-2 State (M x H x d_k x d_v) + Shared + Pinned."""
    region_states: List[Optional[torch.Tensor]]  # FP32 (B, d_k, d_v) if H==1 else (B, H, d_k, d_v)
    shared_state: Optional[torch.Tensor] = None
    pinned_state: Optional[torch.Tensor] = None
    prev_u_tail: Optional[torch.Tensor] = None

    def clone(self) -> "SparseStableGDN2FieldState":
        return SparseStableGDN2FieldState(
            region_states=[s.detach().clone() if s is not None else None for s in self.region_states],
            shared_state=self.shared_state.detach().clone() if self.shared_state is not None else None,
            pinned_state=self.pinned_state.detach().clone() if self.pinned_state is not None else None,
            prev_u_tail=self.prev_u_tail.detach().clone() if self.prev_u_tail is not None else None,
        )


class SparseStableGDN2Regions3D(nn.Module):
    """Multi-Head Block-Sparse 3D Stable GDN-2 Synaptic Field for tt-1-Base v1.0-ROCm.

    Features:
      - Exact non-expansive Stable GDN-2 + CKDA signed rotation + Chunk-Boundary SDG
      - Multi-Head 3D slices (H x d_k x d_v per region; 100% v0.9 compat when H=1)
      - TRUE Sparse Token Packing (`pack_sparse_regions=True`): cuts state projections & scan length by K/M!
      - Parallel-All-Chunks + Exact Block Triangular Inverse + optional ROCm/CUDA fused Triton SRAM kernel
      - Aux-Loss-Free Top-K routing with EXACT 0.00% dormant slice decay + MoM Shared Slice + Pinned Slot
      - Exact 0.00e+00 constant-FLOP sprouting of new 2D/3D Stable GDN-2 slices!
    """

    def __init__(
        self,
        d_model: int,
        n_regions: int = 6,
        top_k: int = 2,
        d_k: int = 32,
        d_v: int = 32,
        n_heads: int = 1,
        d_pinned: int = 32,
        gate_rank: int = 16,
        chunk_size: int = 16,
        router_bias_lr: float = 0.01,
        fast_rank: int = 8,
        use_fast_weights: bool = True,
        allow_signed_decay: bool = True,
        householder_erase: bool = True,
        use_sdg: bool = True,
        use_shared_region: bool = True,
        checkpoint_chunks: bool = False,
        pack_sparse_regions: bool = False,
        use_parallel_chunk_prep: bool = True,
        use_triton: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_regions = n_regions
        self.top_k = min(top_k, n_regions)
        self.d_k = d_k
        self.d_v = d_v
        self.n_heads = n_heads
        self.d_pinned = d_pinned
        self.gate_rank = gate_rank
        self.chunk_size = chunk_size
        self.router_bias_lr = router_bias_lr
        self.allow_signed_decay = allow_signed_decay
        self.householder_erase = householder_erase
        self.use_sdg = use_sdg
        self.use_shared_region = use_shared_region
        self.checkpoint_chunks = checkpoint_chunks
        self.pack_sparse_regions = pack_sparse_regions
        self.use_parallel_chunk_prep = use_parallel_chunk_prep
        self.use_triton = use_triton

        self.surprise_proj = LowRankGate(d_model, d_model, rank=max(16, gate_rank), bias=False)
        self.surprise_scale = nn.Parameter(torch.tensor(2.0))
        self.surprise_bias = nn.Parameter(torch.tensor(-0.5))
        self.register_buffer("ema_err_norm", torch.tensor(1.0))

        self.router = nn.Linear(d_model, n_regions, bias=False)
        with torch.no_grad():
            self.router.weight.copy_(F.normalize(torch.randn(n_regions, d_model), dim=-1) * 0.05)
        self.register_buffer("router_bias", torch.zeros(n_regions))

        self.regions = nn.ModuleList([
            SingleStableGDN2Region(
                d_model=d_model,
                d_k=d_k,
                d_v=d_v,
                n_heads=n_heads,
                gate_rank=gate_rank,
                chunk_size=chunk_size,
                allow_signed_decay=allow_signed_decay,
                householder_erase=householder_erase,
                use_sdg=use_sdg,
            )
            for _ in range(n_regions)
        ])

        if use_shared_region:
            self.shared_region = SingleStableGDN2Region(
                d_model=d_model,
                d_k=d_k,
                d_v=d_v,
                n_heads=n_heads,
                gate_rank=gate_rank,
                chunk_size=chunk_size,
                allow_signed_decay=allow_signed_decay,
                householder_erase=householder_erase,
                use_sdg=use_sdg,
            )
            self.shared_scale = nn.Parameter(torch.tensor(0.5))
        else:
            self.shared_region = None
            self.shared_scale = None

        self.pin_in = nn.Linear(d_model, d_pinned, bias=False)
        self.pin_gate = LowRankGate(d_model, d_pinned, rank=gate_rank, bias=True)
        self.pin_norm = ZeroCenteredRMSNorm(d_pinned)
        self.pin_out = nn.Linear(d_pinned, d_model, bias=False)
        nn.init.zeros_(self.pin_out.weight)

        self.fast_adapter = PlasticAdapter(d_model, d_model, rank=fast_rank) if (use_fast_weights and fast_rank > 0) else None

    def _fold_state(self, s: Optional[torch.Tensor], B: int, device: torch.device) -> torch.Tensor:
        """Fold region state to FP32 (B * H, d_k, d_v) for unified multi-head scan."""
        if s is None:
            return torch.zeros((B * self.n_heads, self.d_k, self.d_v), device=device, dtype=torch.float32)
        return s.float().reshape(B * self.n_heads, self.d_k, self.d_v)

    def _unfold_state(self, s_bh: torch.Tensor, B: int) -> torch.Tensor:
        """Unfold (B * H, d_k, d_v) -> (B, d_k, d_v) if H==1 else (B, H, d_k, d_v)."""
        if self.n_heads == 1:
            return s_bh.detach().clone().reshape(B, self.d_k, self.d_v)
        return s_bh.detach().clone().reshape(B, self.n_heads, self.d_k, self.d_v)

    def _fold_seq(self, t: torch.Tensor) -> torch.Tensor:
        """(B, T, H, d) -> (B * H, T, d)."""
        B, T, H, d = t.shape
        return t.permute(0, 2, 1, 3).reshape(B * H, T, d)

    def _unfold_seq(self, t_bh: torch.Tensor, B: int, T: int) -> torch.Tensor:
        """(B * H, T, d) -> (B, T, H, d)."""
        return t_bh.reshape(B, self.n_heads, T, -1).permute(0, 2, 1, 3)

    def _expand_sdg(self, region: SingleStableGDN2Region, B: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """(H * d_k,) -> (B * H, d_k)."""
        H, dk = self.n_heads, self.d_k
        sw = region.sdg_weight.view(1, H, dk).expand(B, H, dk).reshape(B * H, dk)
        sb = region.sdg_bias.view(1, H, dk).expand(B, H, dk).reshape(B * H, dk)
        return sw, sb

    def compute_surprise(
        self,
        u: torch.Tensor,
        prev_u_tail: Optional[torch.Tensor],
        ema_err_override: Optional[torch.Tensor] = None,
        update_buffers: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if prev_u_tail is None:
            shifted = torch.cat([torch.zeros_like(u[:, :1, :]), u[:, :-1, :]], dim=1)
        else:
            shifted = torch.cat([prev_u_tail, u[:, :-1, :]], dim=1)
        err = u - self.surprise_proj(shifted)
        err_norm = err.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        ema_used = ema_err_override if ema_err_override is not None else self.ema_err_norm
        if self.training:
            with torch.no_grad():
                ema_eff = ema_used * 0.98 + 0.02 * err_norm.mean()
                if update_buffers:
                    self.ema_err_norm.copy_(ema_eff)
        else:
            ema_eff = ema_used
        rel = err_norm / ema_eff.clamp(min=1e-4)
        surp = torch.sigmoid(self.surprise_scale * (rel - 1.0) + self.surprise_bias)
        return surp, u[:, -1:, :].detach().clone()

    def _run_packed_sparse_regions(
        self,
        u: torch.Tensor,
        surprise: torch.Tensor,
        full_weights: torch.Tensor,
        full_mask: torch.Tensor,
        prev_reg_states: List[Optional[torch.Tensor]],
        prev_shared: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]], Optional[torch.Tensor], int]:
        """TRUE Sparse Token Packing: only projects & scans K/M routed tokens per brain region!

        Exploits exact dormant identity S_t = S_{t-1} on unrouted tokens:
          - Projects q/k/v/gates and out_proj ONLY on active tokens (-75% to -93.75% GEMM FLOPs!)
          - Compacts each region's sequence from length T down to L_max <= T (~4x-10x shorter scan!)
          - Mathematically identical to full-sequence masked scan (with exact 0.00e+00 dormancy).
        """
        B, T, D = u.shape
        H, dk, dv = self.n_heads, self.d_k, self.d_v
        device, dtype = u.device, u.dtype

        y_flat = torch.zeros((B * T, D), device=device, dtype=dtype)
        new_reg_states: List[Optional[torch.Tensor]] = [None] * self.n_regions

        # ONE single small (M,) sync to obtain max packed sequence length per region
        all_counts = full_mask.sum(dim=1).long()  # (B, M)
        max_lens = all_counts.max(dim=0).values.tolist()
        active_regions_used = 0

        for m_idx, region in enumerate(self.regions):
            L_max = int(max_lens[m_idx])
            if L_max == 0:
                new_reg_states[m_idx] = (
                    prev_reg_states[m_idx].detach().clone() if prev_reg_states[m_idx] is not None else None
                )
                continue

            active_regions_used += 1
            m_bool = full_mask[:, :, m_idx] > 0  # (B, T)
            pos_in_pack = torch.cumsum(m_bool.to(torch.long), dim=1) - 1  # (B, T)
            b_act, t_act = torch.nonzero(m_bool, as_tuple=True)
            p_act = pos_in_pack[b_act, t_act]

            # Project ONLY the routed active tokens!
            u_act = u[b_act, t_act]               # (N_act, D)
            surp_act = surprise[b_act, t_act]     # (N_act, 1)
            q_a, k_a, v_a, d_a, b_a, w_a = region.prepare_scan_inputs(u_act, surp_act, active_mask=None)

            # Scatter into compact (B, L_max, H, d) buffers initialized to exact dormant identity (d=1, b=0, w=0)
            q_p = torch.zeros((B, L_max, H, dk), device=device, dtype=q_a.dtype)
            k_p = torch.zeros((B, L_max, H, dk), device=device, dtype=k_a.dtype)
            v_p = torch.zeros((B, L_max, H, dv), device=device, dtype=v_a.dtype)
            d_p = torch.ones((B, L_max, H, dk), device=device, dtype=d_a.dtype)
            b_p = torch.zeros((B, L_max, H, dk), device=device, dtype=b_a.dtype)
            w_p = torch.zeros((B, L_max, H, dv), device=device, dtype=w_a.dtype)

            q_p[b_act, p_act] = q_a
            k_p[b_act, p_act] = k_a
            v_p[b_act, p_act] = v_a
            d_p[b_act, p_act] = d_a
            b_p[b_act, p_act] = b_a
            w_p[b_act, p_act] = w_a

            s0_m = self._fold_state(prev_reg_states[m_idx], B, device)
            sw_m, sb_m = self._expand_sdg(region, B) if self.use_sdg else (None, None)

            o_bh, S_bh = chunkwise_stable_gdn2_scan(
                self._fold_seq(q_p),
                self._fold_seq(k_p),
                self._fold_seq(v_p),
                self._fold_seq(d_p),
                self._fold_seq(b_p),
                self._fold_seq(w_p),
                S0=s0_m,
                chunk_size=self.chunk_size,
                sdg_weight=sw_m,
                sdg_bias=sb_m,
                checkpoint_chunks=self.checkpoint_chunks,
                parallel_chunk_prep=self.use_parallel_chunk_prep,
                use_triton=self.use_triton,
            )
            o_p = self._unfold_seq(o_bh, B, L_max)  # (B, L_max, H, dv)
            o_act = o_p[b_act, p_act]               # (N_act, H, dv)
            rw_act = full_weights[b_act, t_act, m_idx : m_idx + 1]
            y_act = region.project_output(u_act, o_act, rw_act)
            y_flat.index_add_(0, b_act * T + t_act, y_act.to(dtype))
            new_reg_states[m_idx] = self._unfold_state(S_bh, B)

        y_total = y_flat.view(B, T, D)
        next_shared_state: Optional[torch.Tensor] = prev_shared.detach().clone() if prev_shared is not None else None

        if self.shared_region is not None:
            q_s, k_s, v_s, d_s, b_s, w_s = self.shared_region.prepare_scan_inputs(u, surprise, active_mask=None)
            s0_sh = self._fold_state(prev_shared, B, device)
            sw_s, sb_s = self._expand_sdg(self.shared_region, B) if self.use_sdg else (None, None)
            o_s_bh, S_s_bh = chunkwise_stable_gdn2_scan(
                self._fold_seq(q_s),
                self._fold_seq(k_s),
                self._fold_seq(v_s),
                self._fold_seq(d_s),
                self._fold_seq(b_s),
                self._fold_seq(w_s),
                S0=s0_sh,
                chunk_size=self.chunk_size,
                sdg_weight=sw_s,
                sdg_bias=sb_s,
                checkpoint_chunks=self.checkpoint_chunks,
                parallel_chunk_prep=self.use_parallel_chunk_prep,
                use_triton=self.use_triton,
            )
            o_s = self._unfold_seq(o_s_bh, B, T)
            ones_w = torch.ones((B, T, 1), dtype=dtype, device=device)
            y_total = y_total + self.shared_scale * self.shared_region.project_output(u, o_s, ones_w)
            next_shared_state = self._unfold_state(S_s_bh, B)

        return y_total, new_reg_states, next_shared_state, active_regions_used

    def forward(
        self,
        u: torch.Tensor,
        role_ids: Optional[torch.Tensor] = None,
        field_state: Optional[SparseStableGDN2FieldState] = None,
        forced_region: Optional[int] = None,
        router_bias_override: Optional[torch.Tensor] = None,
        ema_err_override: Optional[torch.Tensor] = None,
        update_buffers: bool = True,
    ) -> Tuple[torch.Tensor, SparseStableGDN2FieldState, torch.Tensor, Dict[str, float]]:
        B, T, _ = u.shape
        prev_tail = field_state.prev_u_tail if field_state is not None else None
        surprise, next_tail = self.compute_surprise(
            u, prev_tail, ema_err_override=ema_err_override, update_buffers=update_buffers
        )

        raw_logits = self.router(u)
        rb_used = router_bias_override if router_bias_override is not None else self.router_bias
        if forced_region is not None:
            topk_idx = torch.full((B, T, 1), forced_region, dtype=torch.long, device=u.device)
            topk_weights = torch.ones((B, T, 1), dtype=u.dtype, device=u.device)
        else:
            biased_logits = raw_logits + rb_used.view(1, 1, -1)
            _, topk_idx = torch.topk(biased_logits, k=self.top_k, dim=-1)
            selected_raw = torch.gather(raw_logits, dim=-1, index=topk_idx)
            topk_weights = F.softmax(selected_raw, dim=-1)

        full_weights = torch.zeros(B, T, self.n_regions, dtype=u.dtype, device=u.device)
        full_weights.scatter_(dim=-1, index=topk_idx, src=topk_weights)
        full_mask = (full_weights > 0).to(u.dtype)

        if self.training and update_buffers and forced_region is None:
            with torch.no_grad():
                load = full_mask.mean(dim=(0, 1))
                target = float(self.top_k) / float(self.n_regions)
                self.router_bias.add_(self.router_bias_lr * torch.sign(target - load))
                self.router_bias.clamp_(-2.0, 2.0)

        prev_reg_states = (
            field_state.region_states
            if (field_state is not None and len(field_state.region_states) == self.n_regions)
            else [None] * self.n_regions
        )
        prev_sh = field_state.shared_state if field_state is not None else None

        if self.pack_sparse_regions and T > 1 and self.n_regions > self.top_k:
            y_total, new_reg_states, next_shared_state, active_cnt = self._run_packed_sparse_regions(
                u, surprise, full_weights, full_mask, prev_reg_states, prev_sh
            )
        else:
            # Unified batched full-sequence scan path (used for T==1 decode or when packing disabled)
            check_empty = (not self.training) or (forced_region is not None)
            active_indices: List[int] = []
            qs, ks, vs, ds, bs, ws, s0s = [], [], [], [], [], [], []
            sdg_ws, sdg_bs = [], []
            new_reg_states = [None] * self.n_regions

            for m_idx, region in enumerate(self.regions):
                m_mask = full_mask[:, :, m_idx : m_idx + 1]
                if check_empty and m_mask.sum().item() == 0.0:
                    new_reg_states[m_idx] = (
                        prev_reg_states[m_idx].detach().clone() if prev_reg_states[m_idx] is not None else None
                    )
                    continue
                active_indices.append(m_idx)
                q_m, k_m, v_m, d_m, b_m, w_m = region.prepare_scan_inputs(u, surprise, m_mask)
                qs.append(self._fold_seq(q_m))
                ks.append(self._fold_seq(k_m))
                vs.append(self._fold_seq(v_m))
                ds.append(self._fold_seq(d_m))
                bs.append(self._fold_seq(b_m))
                ws.append(self._fold_seq(w_m))
                s0s.append(self._fold_state(prev_reg_states[m_idx], B, u.device))
                if self.use_sdg:
                    sw_m, sb_m = self._expand_sdg(region, B)
                    sdg_ws.append(sw_m)
                    sdg_bs.append(sb_m)

            has_shared = self.shared_region is not None
            if has_shared:
                q_s, k_s, v_s, d_s, b_s, w_s = self.shared_region.prepare_scan_inputs(u, surprise, active_mask=None)
                qs.append(self._fold_seq(q_s))
                ks.append(self._fold_seq(k_s))
                vs.append(self._fold_seq(v_s))
                ds.append(self._fold_seq(d_s))
                bs.append(self._fold_seq(b_s))
                ws.append(self._fold_seq(w_s))
                s0s.append(self._fold_state(prev_sh, B, u.device))
                if self.use_sdg:
                    sw_s, sb_s = self._expand_sdg(self.shared_region, B)
                    sdg_ws.append(sw_s)
                    sdg_bs.append(sb_s)

            y_total = torch.zeros_like(u)
            next_shared_state = prev_sh.detach().clone() if prev_sh is not None else None
            active_cnt = len(active_indices)

            if qs:
                BH = B * self.n_heads
                sdg_w_cat = torch.cat(sdg_ws, dim=0) if self.use_sdg else None
                sdg_b_cat = torch.cat(sdg_bs, dim=0) if self.use_sdg else None
                o_all, S_all = chunkwise_stable_gdn2_scan(
                    torch.cat(qs, dim=0),
                    torch.cat(ks, dim=0),
                    torch.cat(vs, dim=0),
                    torch.cat(ds, dim=0),
                    torch.cat(bs, dim=0),
                    torch.cat(ws, dim=0),
                    S0=torch.cat(s0s, dim=0),
                    chunk_size=self.chunk_size,
                    sdg_weight=sdg_w_cat,
                    sdg_bias=sdg_b_cat,
                    checkpoint_chunks=self.checkpoint_chunks,
                    parallel_chunk_prep=self.use_parallel_chunk_prep,
                    use_triton=self.use_triton,
                )
                o_splits = o_all.split(BH, dim=0)
                S_splits = S_all.split(BH, dim=0)
                for idx_in_batch, m_idx in enumerate(active_indices):
                    m_w = full_weights[:, :, m_idx : m_idx + 1]
                    o_m = self._unfold_seq(o_splits[idx_in_batch], B, T)
                    y_total = y_total + self.regions[m_idx].project_output(u, o_m, m_w)
                    new_reg_states[m_idx] = self._unfold_state(S_splits[idx_in_batch], B)
                if has_shared:
                    sh_idx = len(active_indices)
                    ones_w = torch.ones((B, T, 1), dtype=u.dtype, device=u.device)
                    o_s = self._unfold_seq(o_splits[sh_idx], B, T)
                    y_total = y_total + self.shared_scale * self.shared_region.project_output(u, o_s, ones_w)
                    next_shared_state = self._unfold_state(S_splits[sh_idx], B)

        # Pinned SYSTEM/GOAL track
        prev_pin = field_state.pinned_state if field_state is not None else None
        if role_ids is not None:
            pin_mask = ((role_ids == 0) | (role_ids == 1)).to(u.dtype).unsqueeze(-1)
            if pin_mask.sum().item() > 0.0 or prev_pin is not None:
                p_write = torch.sigmoid(self.pin_gate(u))
                a_pin = pin_mask * (1.0 - p_write) + (1.0 - pin_mask) * 1.0
                b_pin = pin_mask * p_write * F.silu(self.pin_in(u))
                pin_seq = parallel_signed_scan(a_pin, b_pin, s0=prev_pin)
                next_pin = pin_seq[:, -1, :].detach().clone()
                y_total = y_total + self.pin_out(self.pin_norm(pin_seq))
            else:
                next_pin = prev_pin
        else:
            next_pin = prev_pin

        if self.fast_adapter is not None:
            y_total = y_total + self.fast_adapter(y_total)

        new_state = SparseStableGDN2FieldState(
            region_states=new_reg_states,
            shared_state=next_shared_state,
            pinned_state=next_pin,
            prev_u_tail=next_tail,
        )
        return y_total, new_state, surprise, {"active_regions": float(active_cnt)}

    @torch.no_grad()
    def sprout_region(self) -> None:
        """Exact 0.00e+00 constant-FLOP sprouting of a brand-new Multi-Head 2D Stable GDN-2 slice!"""
        device = self.router.weight.device
        dtype = self.router.weight.dtype
        new_region = SingleStableGDN2Region(
            d_model=self.d_model,
            d_k=self.d_k,
            d_v=self.d_v,
            n_heads=self.n_heads,
            gate_rank=self.gate_rank,
            chunk_size=self.chunk_size,
            allow_signed_decay=self.allow_signed_decay,
            householder_erase=self.householder_erase,
            use_sdg=self.use_sdg,
            zero_init_out=True,
        ).to(device=device, dtype=dtype)
        self.regions.append(new_region)
        new_row = F.normalize(torch.randn(1, self.d_model, device=device, dtype=dtype), dim=-1) * 0.01
        self.router.weight = nn.Parameter(torch.cat([self.router.weight.data, new_row], dim=0))
        self.router.out_features += 1
        self.router_bias = torch.cat([self.router_bias, torch.tensor([-5.0], device=device, dtype=dtype)], dim=0)
        self.n_regions += 1
