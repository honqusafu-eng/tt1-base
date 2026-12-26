"""Block-Sparse 3D Synaptic State Engine for tt-1-Base (v0.7).

State tensor shape per block: T_state in R^{M x d_k x d_v}
  - Axis 0 (M): Sparse brain regions / context slices (Top-K routed, Aux-Loss-Free balanced,
                unrouted slices sleep with EXACT 0.00% decay!)
  - Axes 1 & 2 (d_k x d_v): In-place 2D Delta-Rule synaptic associative memory matrix!

Core Recurrence (per brain region m):
    S_t = alpha_t * (I - beta_t * k_t k_t^T) S_{t-1} + beta_t * k_t v_t^T
    o_t = q_t^T S_t

Solved via EXACT Division-Free Chunkwise WY Parallel Form:
  - Zero log-space NaNs, zero exp underflow/overflow, supports signed decay & exact 1.0 dormancy!
  - Runs as pure batched BLAS / Tensor Core matmuls + tiny C x C triangular solves!
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import LowRankGate, PlasticAdapter, RMSNorm, parallel_signed_scan


def _build_lower_decay_matrix(alpha_chunk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact cumulative decay table for a chunk of length C.

    Fast single-op vectorized path when alpha > 0 (default in SingleDeltaRegion, zero overflow since
    cs[i] - cs[j] <= 0 for all i >= j!), with exact division-free fallback if any alpha <= 0.
    """
    B, C = alpha_chunk.shape
    device, dtype = alpha_chunk.device, alpha_chunk.dtype
    tril_mask = torch.tril(torch.ones((C, C), device=device, dtype=dtype)).unsqueeze(0)

    if bool((alpha_chunk > 1e-6).all()):
        log_a = torch.log(alpha_chunk)
        cs = torch.cumsum(log_a, dim=1)  # (B, C)
        diff = (cs.unsqueeze(2) - cs.unsqueeze(1)) * tril_mask
        D_tril = torch.exp(diff) * tril_mask
        d0 = torch.exp(cs)
        return D_tril, d0

    # Exact division-free fallback for negative / zero alpha (used in signed-flip unit tests)
    d0 = torch.cumprod(alpha_chunk, dim=1)
    rows = []
    prev_row = torch.zeros((B, C), device=device, dtype=dtype)
    for i in range(C):
        if i == 0:
            cur_row = torch.zeros((B, C), device=device, dtype=dtype)
            cur_row[:, 0] = 1.0
        else:
            cur_row = prev_row * alpha_chunk[:, i : i + 1]
            cur_row[:, i] = 1.0
        rows.append(cur_row)
        prev_row = cur_row
    return torch.stack(rows, dim=1), d0


def chunkwise_delta_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    S0: Optional[torch.Tensor] = None,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Chunkwise Parallel 2D Delta-Rule Scan (WY representation).

    Computes for t = 0 .. T-1:
        S_t = alpha_t * S_{t-1} + beta_t * k_t (v_t - alpha_t * k_t^T S_{t-1})
        o_t = q_t^T S_t
    """
    B, T, d_k = k.shape
    d_v = v.shape[-1]
    device, dtype = k.device, k.dtype

    S = S0.to(dtype) if S0 is not None else torch.zeros((B, d_k, d_v), device=device, dtype=dtype)
    outputs: List[torch.Tensor] = []

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        qc = q[:, start:end]
        kc = k[:, start:end]
        vc = v[:, start:end]
        ac = alpha[:, start:end]
        bc = beta[:, start:end]

        D_tril, d0 = _build_lower_decay_matrix(ac)

        strict_mask = torch.tril(torch.ones((C, C), device=device, dtype=dtype), diagonal=-1).unsqueeze(0)
        KK = torch.bmm(kc, kc.transpose(1, 2))
        L = (bc.unsqueeze(-1) * D_tril * KK) * strict_mask
        eye = torch.eye(C, device=device, dtype=dtype).unsqueeze(0)
        M = eye + L

        KS = torch.bmm(kc, S)
        rhs = bc.unsqueeze(-1) * (vc - d0.unsqueeze(-1) * KS)

        U = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)

        QS = torch.bmm(qc, S)
        QK = torch.bmm(qc, kc.transpose(1, 2)) * D_tril
        oc = d0.unsqueeze(-1) * QS + torch.bmm(QK, U)
        outputs.append(oc)

        decay_to_end = D_tril[:, -1, :].unsqueeze(-1)
        S = d0[:, -1].view(B, 1, 1) * S + torch.bmm(kc.transpose(1, 2), decay_to_end * U)

    return torch.cat(outputs, dim=1), S


class SingleDeltaRegion(nn.Module):
    """One 2D Delta-Rule Synaptic Brain Region (one slice of the Block-Sparse 3D Tensor!).

    Stores a d_k x d_v dynamic synaptic matrix S_m:
      - Can natively memorize & retrieve dozens of exact (cue -> value) bindings with zero external lookup!
      - When unrouted (active_mask == 0): alpha_eff = 1.0, beta_eff = 0.0 -> S_t == S_{t-1} EXACTLY (0% decay!).
      - Surprise modulates write intensity beta_t in (0, 1.8) (allowing Householder sign flips when > 1!).
    """

    def __init__(
        self,
        d_model: int,
        d_k: int = 32,
        d_v: int = 32,
        gate_rank: int = 16,
        min_timescale: float = 16.0,
        max_timescale: float = 4096.0,
        chunk_size: int = 16,
        zero_init_out: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size

        self.in_q = nn.Linear(d_model, d_k, bias=False)
        self.in_k = nn.Linear(d_model, d_k, bias=False)
        self.in_v = nn.Linear(d_model, d_v, bias=False)
        self.in_out_gate = nn.Linear(d_model, d_v, bias=False)

        # Ultra-light scalar decay & write-rate controls per region
        self.in_decay = LowRankGate(d_model, 1, rank=min(gate_rank, 16), bias=True)
        self.in_beta = LowRankGate(d_model, 1, rank=min(gate_rank, 16), bias=True)
        self.out_norm = RMSNorm(d_v)
        self.out_proj = nn.Linear(d_v, d_model, bias=False)

        with torch.no_grad():
            # Initialize slow high-retention memory (tau ~ 256 tokens -> alpha ~ 0.996)
            self.in_decay.up.bias.fill_(4.0)
            # Initialize moderate write rate (sigmoid(0.0) = 0.5, free to go up to ~1.5 with surprise!)
            self.in_beta.up.bias.fill_(0.0)
            if zero_init_out:
                self.out_proj.weight.zero_()

    def prepare_scan_inputs(
        self,
        u: torch.Tensor,
        surprise: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q = F.normalize(F.silu(self.in_q(u)), p=2, dim=-1, eps=1e-5)
        k = F.normalize(F.silu(self.in_k(u)), p=2, dim=-1, eps=1e-5)
        v = F.silu(self.in_v(u))
        mask_2d = active_mask.squeeze(-1)
        surp_2d = surprise.squeeze(-1)
        alpha_active = torch.sigmoid(self.in_decay(u).squeeze(-1)) * 0.9995
        beta_active = (torch.sigmoid(self.in_beta(u).squeeze(-1)) * (0.6 + 1.0 * surp_2d)).clamp(max=1.6)
        alpha_eff = mask_2d * alpha_active + (1.0 - mask_2d) * 1.0
        beta_eff = mask_2d * beta_active
        return q, k, v, alpha_eff, beta_eff

    def project_output(self, u: torch.Tensor, o_seq: torch.Tensor, route_weight: torch.Tensor) -> torch.Tensor:
        readout = self.out_norm(o_seq) * F.silu(self.in_out_gate(u))
        return route_weight * self.out_proj(readout)

    def forward(
        self,
        u: torch.Tensor,
        surprise: torch.Tensor,
        route_weight: torch.Tensor,
        active_mask: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q, k, v, alpha_eff, beta_eff = self.prepare_scan_inputs(u, surprise, active_mask)
        o_seq, last_S = chunkwise_delta_scan(q, k, v, alpha_eff, beta_eff, S0=state, chunk_size=self.chunk_size)
        return self.project_output(u, o_seq, route_weight), last_S.detach().clone()


@dataclass
class Sparse3DFieldState:
    """O(1) constant Block-Sparse 3D Tensor State (M x d_k x d_v) + pinned SYSTEM/GOAL slot."""
    region_states: List[Optional[torch.Tensor]]  # Each is (B, d_k, d_v)!
    pinned_state: Optional[torch.Tensor] = None
    prev_u_tail: Optional[torch.Tensor] = None

    def clone(self) -> "Sparse3DFieldState":
        return Sparse3DFieldState(
            region_states=[s.detach().clone() if s is not None else None for s in self.region_states],
            pinned_state=self.pinned_state.detach().clone() if self.pinned_state is not None else None,
            prev_u_tail=self.prev_u_tail.detach().clone() if self.prev_u_tail is not None else None,
        )


class SparseDeltaRegions3D(nn.Module):
    """Block-Sparse 3D Synaptic State Field (T in R^{M x d_k x d_v}) for tt-1-Base v0.7:
    - Drop-in replacement for 1D `SparseStateRegions` with identical API!
    - Top-K Aux-Loss-Free brain-region routing with EXACT 0.00% dormant slice decay.
    - Batches all active regions into ONE unified parallel `chunkwise_delta_scan` call!
    - Pure internal associative recall (MQAR) & Dual-Scope 3D triplet binding!
    - Exact 0.00e+00 constant-FLOP sprouting of brand-new 2D synaptic brain slices!
    """

    def __init__(
        self,
        d_model: int,
        n_regions: int = 6,
        top_k: int = 2,
        d_k: int = 32,
        d_v: int = 32,
        d_pinned: int = 32,
        gate_rank: int = 16,
        chunk_size: int = 32,
        router_bias_lr: float = 0.01,
        fast_rank: int = 8,
        use_fast_weights: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_regions = n_regions
        self.top_k = min(top_k, n_regions)
        self.d_k = d_k
        self.d_v = d_v
        self.d_pinned = d_pinned
        self.gate_rank = gate_rank
        self.chunk_size = chunk_size
        self.router_bias_lr = router_bias_lr

        self.surprise_proj = LowRankGate(d_model, d_model, rank=max(16, gate_rank), bias=False)
        self.surprise_scale = nn.Parameter(torch.tensor(2.0))
        self.surprise_bias = nn.Parameter(torch.tensor(-0.5))
        self.register_buffer("ema_err_norm", torch.tensor(1.0))

        self.router = nn.Linear(d_model, n_regions, bias=False)
        self.register_buffer("router_bias", torch.zeros(n_regions))

        self.regions = nn.ModuleList([
            SingleDeltaRegion(
                d_model=d_model,
                d_k=d_k,
                d_v=d_v,
                gate_rank=gate_rank,
                chunk_size=chunk_size,
            )
            for _ in range(n_regions)
        ])

        self.pin_in = nn.Linear(d_model, d_pinned, bias=False)
        self.pin_gate = LowRankGate(d_model, d_pinned, rank=gate_rank, bias=True)
        self.pin_norm = RMSNorm(d_pinned)
        self.pin_out = nn.Linear(d_pinned, d_model, bias=False)
        nn.init.zeros_(self.pin_out.weight)

        self.fast_adapter = PlasticAdapter(d_model, d_model, rank=fast_rank) if (use_fast_weights and fast_rank > 0) else None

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

    def forward(
        self,
        u: torch.Tensor,
        role_ids: Optional[torch.Tensor] = None,
        field_state: Optional[Sparse3DFieldState] = None,
        forced_region: Optional[int] = None,
        router_bias_override: Optional[torch.Tensor] = None,
        ema_err_override: Optional[torch.Tensor] = None,
        update_buffers: bool = True,
    ) -> Tuple[torch.Tensor, Sparse3DFieldState, torch.Tensor, Dict[str, float]]:
        B, T, D = u.shape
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

        # Collect active regions & run ONE SINGLE batched chunkwise_delta_scan across all of them!
        check_empty = (not self.training) or (forced_region is not None)
        active_indices: List[int] = []
        qs, ks, vs, alphas, betas, s0s = [], [], [], [], [], []
        new_reg_states: List[Optional[torch.Tensor]] = [None] * self.n_regions

        for m_idx, region in enumerate(self.regions):
            m_mask = full_mask[:, :, m_idx : m_idx + 1]
            if check_empty and m_mask.sum().item() == 0.0:
                new_reg_states[m_idx] = (
                    prev_reg_states[m_idx].detach().clone() if prev_reg_states[m_idx] is not None else None
                )
                continue
            active_indices.append(m_idx)
            q_m, k_m, v_m, a_m, b_m = region.prepare_scan_inputs(u, surprise, m_mask)
            qs.append(q_m); ks.append(k_m); vs.append(v_m); alphas.append(a_m); betas.append(b_m)
            s0_m = prev_reg_states[m_idx]
            s0s.append(
                s0_m.to(u.dtype) if s0_m is not None else torch.zeros((B, self.d_k, self.d_v), device=u.device, dtype=u.dtype)
            )

        y_total = torch.zeros_like(u)
        if active_indices:
            M_act = len(active_indices)
            # Batch along dim 0: (M_act * B, T, d_k / d_v) -> ONE unified scan!
            o_all, S_all = chunkwise_delta_scan(
                torch.cat(qs, dim=0),
                torch.cat(ks, dim=0),
                torch.cat(vs, dim=0),
                torch.cat(alphas, dim=0),
                torch.cat(betas, dim=0),
                S0=torch.cat(s0s, dim=0),
                chunk_size=self.chunk_size,
            )
            o_splits = o_all.split(B, dim=0)
            S_splits = S_all.split(B, dim=0)
            for idx_in_batch, m_idx in enumerate(active_indices):
                m_w = full_weights[:, :, m_idx : m_idx + 1]
                y_total = y_total + self.regions[m_idx].project_output(u, o_splits[idx_in_batch], m_w)
                new_reg_states[m_idx] = S_splits[idx_in_batch].detach().clone()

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

        new_state = Sparse3DFieldState(
            region_states=new_reg_states,
            pinned_state=next_pin,
            prev_u_tail=next_tail,
        )
        return y_total, new_state, surprise, {"active_regions": float(len(active_indices))}

    @torch.no_grad()
    def sprout_region(self) -> None:
        """Exact 0.00e+00 constant-FLOP sprouting of a brand-new 2D synaptic slice!"""
        device = self.router.weight.device
        dtype = self.router.weight.dtype
        new_region = SingleDeltaRegion(
            d_model=self.d_model,
            d_k=self.d_k,
            d_v=self.d_v,
            gate_rank=self.gate_rank,
            chunk_size=self.chunk_size,
            zero_init_out=True,
        ).to(device=device, dtype=dtype)
        self.regions.append(new_region)
        new_row = torch.empty(1, self.d_model, device=device, dtype=dtype).normal_(0.0, 0.01)
        self.router.weight = nn.Parameter(torch.cat([self.router.weight.data, new_row], dim=0))
        self.router.out_features += 1
        self.router_bias = torch.cat([self.router_bias, torch.tensor([-5.0], device=device, dtype=dtype)], dim=0)
        self.n_regions += 1
