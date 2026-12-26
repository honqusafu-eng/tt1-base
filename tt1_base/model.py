import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RoleID, TT1Config
from .delta3d import SparseDeltaRegions3D
from .layers import (
    CausalBayesianSpecialist,
    MultiScaleCausalConv,
    PlasticAdapter,
    RMSNorm,
    SparseFieldState,
    SparseStateRegions,
    SparseSwiGLU,
)
from .stable_gdn2 import SparseStableGDN2Regions3D, ZeroCenteredRMSNorm


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = 1024,
    fast_head: Optional[nn.Module] = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Memory-efficient exact Linear + Cross-Entropy without materializing full (B, T, V) logits.

    Uses per-chunk activation checkpointing so peak logits VRAM is O(chunk_tokens * V) instead of
    O(B * T * V), cutting vocabulary logits VRAM by ~90-95% with mathematically identical loss & grads.
    """
    h_flat = hidden.reshape(-1, hidden.size(-1))
    t_flat = targets.reshape(-1)
    n_tokens = h_flat.size(0)
    n_valid = (t_flat != ignore_index).sum()

    def _chunk_ce(h_c: torch.Tensor, w_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits_c = F.linear(h_c, w_c)
        if fast_head is not None:
            logits_c = logits_c + fast_head(h_c)
        return F.cross_entropy(logits_c.float(), t_c, ignore_index=ignore_index, reduction="sum")

    total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and (n_tokens > chunk_tokens)
    for start in range(0, n_tokens, chunk_tokens):
        end = min(start + chunk_tokens, n_tokens)
        h_c = h_flat[start:end]
        t_c = t_flat[start:end]
        if use_ckpt:
            c_loss = torch.utils.checkpoint.checkpoint(_chunk_ce, h_c, lm_weight, t_c, use_reentrant=False)
        else:
            c_loss = _chunk_ce(h_c, lm_weight, t_c)
        total_loss = total_loss + c_loss

    return total_loss / n_valid.to(total_loss.dtype).clamp(min=1.0)


@dataclass
class TT1BlockState:
    conv_cache: Optional[List[torch.Tensor]] = None
    field_state: Optional[object] = None

    def clone(self) -> "TT1BlockState":
        return TT1BlockState(
            conv_cache=[c.detach().clone() for c in self.conv_cache] if self.conv_cache is not None else None,
            field_state=self.field_state.clone() if self.field_state is not None else None,
        )


@dataclass
class BrainSnapshot:
    """O(1) KB-scale instant snapshot of the entire tt-1-Base Agent brain for millisecond rollback!"""
    stream_states: Optional[List[List[TT1BlockState]]]
    fast_weights: List[torch.Tensor]
    ema_token_loss: torch.Tensor

    def size_bytes(self) -> int:
        total = self.ema_token_loss.numel() * self.ema_token_loss.element_size()
        for t in self.fast_weights:
            total += t.numel() * t.element_size()
        if self.stream_states is not None:
            for lp in self.stream_states:
                for st in lp:
                    if st.conv_cache is not None:
                        for c in st.conv_cache:
                            total += c.numel() * c.element_size()
                    if st.field_state is not None:
                        for r in st.field_state.region_states:
                            if r is not None:
                                total += r.numel() * r.element_size()
                        sh = getattr(st.field_state, "shared_state", None)
                        if sh is not None:
                            total += sh.numel() * sh.element_size()
                        if st.field_state.pinned_state is not None:
                            total += st.field_state.pinned_state.numel() * st.field_state.pinned_state.element_size()
                        if st.field_state.prev_u_tail is not None:
                            total += st.field_state.prev_u_tail.numel() * st.field_state.prev_u_tail.element_size()
        return total


class TT1Block(nn.Module):
    """One core block of tt-1-Base (v0.9 Stable GDN-2 + CKDA + SDG):
    1. Multi-Scale Causal Conv Field + Local Wave Bypass
    2. Sparse Brain-Region State Field: 1D vector | v0.7 3D GDN | v0.9 3D Stable GDN-2 (+CKDA+SDG+MoM)
    3. Agent Observation Sifter (Surprise-Driven MoD skips heavy FFN on boring TOOL_OBS logs!)
    4. Sparse SwiGLU (Shared Expert + Top-K Routed Experts)
    """

    def __init__(self, cfg: TT1Config):
        super().__init__()
        self.cfg = cfg
        norm_cls = ZeroCenteredRMSNorm if cfg.state_mode == "stable_gdn2_3d" else RMSNorm
        self.norm1 = norm_cls(cfg.d_model)
        self.local_conv = MultiScaleCausalConv(
            cfg.d_model, kernels=cfg.conv_kernels, dilations=cfg.conv_dilations
        )
        if cfg.state_mode == "stable_gdn2_3d":
            self.state_regions = SparseStableGDN2Regions3D(
                d_model=cfg.d_model,
                n_regions=cfg.n_state_regions,
                top_k=cfg.top_k_state,
                d_k=cfg.delta_d_k,
                d_v=cfg.delta_d_v,
                n_heads=getattr(cfg, "n_state_heads", 1),
                d_pinned=cfg.d_pinned,
                gate_rank=cfg.gate_rank,
                chunk_size=cfg.delta_chunk_size,
                router_bias_lr=cfg.router_bias_lr,
                fast_rank=cfg.fast_rank,
                use_fast_weights=cfg.use_fast_weights,
                allow_signed_decay=getattr(cfg, "gdn2_signed_decay", True),
                householder_erase=getattr(cfg, "gdn2_householder_erase", True),
                use_sdg=getattr(cfg, "gdn2_use_sdg", True),
                use_shared_region=getattr(cfg, "gdn2_use_shared_region", True),
                checkpoint_chunks=getattr(cfg, "scan_checkpoint_chunks", False),
                pack_sparse_regions=getattr(cfg, "pack_sparse_regions", False),
                use_parallel_chunk_prep=getattr(cfg, "use_parallel_chunk_prep", True),
                use_triton=getattr(cfg, "use_triton_gdn2", False),
            )
        elif cfg.state_mode == "block_sparse_3d":
            self.state_regions = SparseDeltaRegions3D(
                d_model=cfg.d_model,
                n_regions=cfg.n_state_regions,
                top_k=cfg.top_k_state,
                d_k=cfg.delta_d_k,
                d_v=cfg.delta_d_v,
                d_pinned=cfg.d_pinned,
                gate_rank=cfg.gate_rank,
                chunk_size=cfg.delta_chunk_size,
                router_bias_lr=cfg.router_bias_lr,
                fast_rank=cfg.fast_rank,
                use_fast_weights=cfg.use_fast_weights,
            )
        else:
            self.state_regions = SparseStateRegions(
                d_model=cfg.d_model,
                n_regions=cfg.n_state_regions,
                top_k=cfg.top_k_state,
                d_state_per_region=cfg.d_state_per_region,
                d_pinned=cfg.d_pinned,
                gate_rank=cfg.gate_rank,
                min_timescale=cfg.min_timescale,
                max_timescale=cfg.max_timescale,
                allow_signed_decay=cfg.allow_signed_decay,
                router_bias_lr=cfg.router_bias_lr,
                fast_rank=cfg.fast_rank,
                use_fast_weights=cfg.use_fast_weights,
            )
        self.norm2 = norm_cls(cfg.d_model)
        self.ffn = SparseSwiGLU(
            d_model=cfg.d_model,
            d_shared=cfg.d_ffn_shared,
            d_expert=cfg.d_ffn_expert,
            n_experts=cfg.n_ffn_experts,
            top_k=cfg.top_k_ffn,
            router_bias_lr=cfg.router_bias_lr,
        )
        self.res_scale_mixer = nn.Parameter(torch.ones(cfg.d_model))
        self.res_scale_local = nn.Parameter(torch.full((cfg.d_model,), 0.5))
        self.res_scale_ffn = nn.Parameter(torch.ones(cfg.d_model))

    def forward(
        self,
        x: torch.Tensor,
        role_ids: Optional[torch.Tensor] = None,
        block_state: Optional[TT1BlockState] = None,
        forced_region: Optional[int] = None,
        st_router_bias_override: Optional[torch.Tensor] = None,
        st_ema_override: Optional[torch.Tensor] = None,
        ffn_router_bias_override: Optional[torch.Tensor] = None,
        update_buffers: bool = True,
    ) -> Tuple[torch.Tensor, TT1BlockState, torch.Tensor, Dict[str, float]]:
        conv_cache = block_state.conv_cache if block_state is not None else None
        f_state = block_state.field_state if block_state is not None else None

        u = self.norm1(x)
        c, new_conv_cache = self.local_conv(u, conv_cache=conv_cache)
        s_out, new_f_state, surprise, r_stats = self.state_regions(
            u + c,
            role_ids=role_ids,
            field_state=f_state,
            forced_region=forced_region,
            router_bias_override=st_router_bias_override,
            ema_err_override=st_ema_override,
            update_buffers=update_buffers,
        )
        x = x + self.res_scale_mixer * s_out + self.res_scale_local * c

        ffn_in = self.norm2(x)
        skipped_frac = 0.0
        if role_ids is not None and self.cfg.obs_skip_ratio > 0.0:
            obs_mask = (role_ids == int(RoleID.TOOL_OBS))
            if obs_mask.any():
                surp_2d = surprise.squeeze(-1)
                obs_surp = surp_2d[obs_mask]
                k_keep = max(1, int(obs_surp.numel() * (1.0 - self.cfg.obs_skip_ratio)))
                thresh = torch.topk(obs_surp, k=k_keep, largest=True).values[-1]
                run_mask = (~obs_mask) | (surp_2d >= thresh)
                skipped_frac = float((~run_mask).float().mean().item())

                flat_in = ffn_in.reshape(-1, ffn_in.size(-1))
                flat_run = run_mask.reshape(-1)
                idx = torch.nonzero(flat_run, as_tuple=True)[0]
                ffn_out_flat = torch.zeros_like(flat_in)
                if idx.numel() > 0:
                    ffn_out_flat[idx] = self.ffn(
                        flat_in[idx],
                        router_bias_override=ffn_router_bias_override,
                        update_buffers=update_buffers,
                    )
                ffn_out = ffn_out_flat.view_as(ffn_in)
            else:
                ffn_out = self.ffn(
                    ffn_in,
                    router_bias_override=ffn_router_bias_override,
                    update_buffers=update_buffers,
                )
        else:
            ffn_out = self.ffn(
                ffn_in,
                router_bias_override=ffn_router_bias_override,
                update_buffers=update_buffers,
            )

        x = x + self.res_scale_ffn * ffn_out
        new_state = TT1BlockState(conv_cache=new_conv_cache, field_state=new_f_state)
        r_stats["obs_ffn_skipped_frac"] = skipped_frac
        return x, new_state, surprise, r_stats


class TT1Model(nn.Module):
    """tt-1-Base (v0.5-Agent-Eco):
    Attention-Free, Key-Value-Free, Sparse Brain-Region, Agent-Native Self-Growing Architecture.
    """

    def __init__(self, cfg: TT1Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # Lightweight role phase conditioning (5 agent roles: SYSTEM/GOAL/THOUGHT/TOOL_CALL/TOOL_OBS)
        self.role_embed = nn.Embedding(5, cfg.d_model)
        nn.init.zeros_(self.role_embed.weight)

        self.core_blocks = nn.ModuleList([TT1Block(cfg) for _ in range(cfg.n_core_layers)])
        self.loop_embeds = nn.Parameter(torch.zeros(cfg.max_loops, cfg.d_model))
        nn.init.normal_(self.loop_embeds, mean=0.0, std=0.02)
        self.inject_gates = nn.Parameter(torch.full((cfg.max_loops,), 0.25))
        if getattr(cfg, "use_loop_gates", False):
            self.loop_step_gates = nn.ModuleList([nn.Linear(cfg.d_model, 1, bias=True) for _ in range(cfg.max_loops)])
        else:
            self.loop_step_gates = None

        norm_cls = ZeroCenteredRMSNorm if cfg.state_mode == "stable_gdn2_3d" else RMSNorm
        self.final_norm = norm_cls(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        # Auxiliary Multi-Token Prediction (t+2) lightweight neck (denser training signal!)
        if cfg.use_mtp:
            self.mtp_neck = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model // 2, bias=False),
                nn.SiLU(),
                nn.Linear(cfg.d_model // 2, cfg.d_model, bias=False),
            )
        else:
            self.mtp_neck = None

        # Role-gated online plastic readout adapter (exact 0.0 until wake updates)
        self.fast_head = PlasticAdapter(cfg.d_model, cfg.vocab_size, rank=cfg.fast_rank) if (cfg.use_fast_weights and cfg.fast_rank > 0) else None
        # Neurogenesis Bayesian Sleep Specialists (strictly causal log-evidence gated -> literal 0.0 forgetting!)
        self.sleep_specialists = nn.ModuleList()
        self.register_buffer("ema_token_loss", torch.tensor(4.0))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) and "pin_out" not in name:
                if self.cfg.state_mode == "stable_gdn2_3d" and name.endswith("state_regions.router"):
                    continue
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None and m.bias.data.abs().max() == 0:
                    nn.init.zeros_(m.bias)
        if self.loop_step_gates is not None:
            for r, g in enumerate(self.loop_step_gates):
                nn.init.zeros_(g.weight)
                # Pass 0 writes strongly (~0.88) for full 1-loop capacity;
                # Pass 1+ starts conservative (~0.18) so unlocking loops mid-training causes zero norm shock!
                nn.init.constant_(g.bias, 2.0 if r == 0 else -1.5)

    def fast_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for m in self.modules():
            if isinstance(m, PlasticAdapter):
                params.extend([m.A, m.B])
        return params

    def slow_parameters(self) -> List[nn.Parameter]:
        fast_ids = {id(p) for p in self.fast_parameters()}
        return [p for p in self.parameters() if id(p) not in fast_ids]

    @torch.no_grad()
    def reset_fast_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, PlasticAdapter):
                m.reset()

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        fast = sum(p.numel() for p in self.fast_parameters())
        dormant = 0
        for blk in self.core_blocks:
            st = blk.state_regions
            if st.n_regions > st.top_k:
                per_reg = sum(p.numel() for p in st.regions[0].parameters())
                dormant += (st.n_regions - st.top_k) * per_reg
            ffn = blk.ffn
            if ffn.n_experts > ffn.top_k:
                per_exp = sum(p.numel() for p in ffn.experts[0].parameters())
                dormant += (ffn.n_experts - ffn.top_k) * per_exp
        for sp in self.sleep_specialists:
            dormant += sum(p.numel() for p in sp.parameters())
        return {
            "total": total,
            "active_1loop": total - dormant,
            "slow": total - fast,
            "fast": fast,
        }

    # ------------------------------------------------------------------
    # Instant O(1) Agent Brain Snapshot & Rollback (<1 ms, KB-scale!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def snapshot(self, stream_states: Optional[List[List[TT1BlockState]]]) -> BrainSnapshot:
        cloned_states = (
            [[st.clone() for st in lp] for lp in stream_states]
            if stream_states is not None
            else None
        )
        cloned_fast = [p.detach().clone() for p in self.fast_parameters()]
        return BrainSnapshot(
            stream_states=cloned_states,
            fast_weights=cloned_fast,
            ema_token_loss=self.ema_token_loss.detach().clone(),
        )

    @torch.no_grad()
    def rollback(self, snap: BrainSnapshot) -> Optional[List[List[TT1BlockState]]]:
        """Instantly rewind brain states + fast weights to a clean pre-mistake snapshot!"""
        for p, saved in zip(self.fast_parameters(), snap.fast_weights):
            p.copy_(saved)
        self.ema_token_loss.copy_(snap.ema_token_loss)
        if snap.stream_states is None:
            return None
        return [[st.clone() for st in lp] for lp in snap.stream_states]

    # ------------------------------------------------------------------
    # Dual-Gear Forward Pass
    # ------------------------------------------------------------------
    def _select_loops(self, role_ids: Optional[torch.Tensor], n_loops: Optional[int]) -> int:
        if n_loops is not None:
            return min(n_loops, self.cfg.max_loops)
        if role_ids is not None:
            if (role_ids == int(RoleID.THOUGHT)).all():
                return min(self.cfg.n_loops_thought, self.cfg.max_loops)
            if (role_ids == int(RoleID.TOOL_CALL)).all():
                return min(self.cfg.n_loops_action, self.cfg.max_loops)
        return min(self.cfg.n_loops, self.cfg.max_loops)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        role_ids: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
        stream_states: Optional[List[List[TT1BlockState]]] = None,
        forced_region: Optional[int] = None,
        active_specialist_train_idx: Optional[int] = None,
        early_exit_entropy: Optional[float] = None,
        return_aux: bool = False,
        return_logits: bool = True,
    ):
        x_emb = self.embed(input_ids)
        if role_ids is not None:
            x_emb = x_emb + self.role_embed(role_ids)
        h = x_emb

        loops = self._select_loops(role_ids, n_loops)
        eff_ee = (
            float(early_exit_entropy)
            if early_exit_entropy is not None
            else float(getattr(self.cfg, "early_exit_entropy", 0.0))
        )
        use_ee = (not self.training) and (eff_ee > 0.0) and (loops > 1) and (active_specialist_train_idx is None)
        need_aux_tensors = return_aux or (len(self.sleep_specialists) > 0)
        use_block_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and getattr(self.cfg, "grad_checkpointing", False)
            and (stream_states is None)
            and (forced_region is None)
            and (active_specialist_train_idx is None)
            and (not need_aux_tensors)
        )

        new_stream_states: List[List[TT1BlockState]] = []
        surprises: List[torch.Tensor] = []
        skipped_fracs: List[float] = []
        loop_gate_means: List[float] = []

        if use_ee:
            B, T = input_ids.shape
            h_final = torch.zeros_like(h)
            exited = torch.zeros((B, T, 1), dtype=torch.bool, device=h.device)
            exit_loops = torch.full((B, T, 1), float(loops), dtype=h.dtype, device=h.device)
        else:
            h_final = None
            exited = None
            exit_loops = None

        loops_executed = 0
        for r in range(loops):
            loops_executed = r + 1
            if r > 0:
                h_in = h + self.inject_gates[r] * x_emb + self.loop_embeds[r]
            else:
                h_in = h + self.loop_embeds[0]

            h_cand = h_in
            lp_states: List[TT1BlockState] = []
            lp_surps: List[torch.Tensor] = []
            for b_idx, blk in enumerate(self.core_blocks):
                if use_block_ckpt:
                    st_rb_snap = blk.state_regions.router_bias.detach().clone()
                    st_ema_snap = blk.state_regions.ema_err_norm.detach().clone()
                    ffn_rb_snap = blk.ffn.router_bias.detach().clone()
                    did_forward = [False]

                    def _ckpt_blk(
                        x_in: torch.Tensor,
                        st_rb: torch.Tensor,
                        st_ema: torch.Tensor,
                        ffn_rb: torch.Tensor,
                        _blk=blk,
                        _did=did_forward,
                    ) -> torch.Tensor:
                        upd = not _did[0]
                        _did[0] = True
                        y_out, _, _, _ = _blk(
                            x_in,
                            role_ids=role_ids,
                            block_state=None,
                            forced_region=None,
                            st_router_bias_override=st_rb,
                            st_ema_override=st_ema,
                            ffn_router_bias_override=ffn_rb,
                            update_buffers=upd,
                        )
                        return y_out

                    h_cand = torch.utils.checkpoint.checkpoint(
                        _ckpt_blk, h_cand, st_rb_snap, st_ema_snap, ffn_rb_snap, use_reentrant=False
                    )
                else:
                    prev_st = None
                    if stream_states is not None and r < len(stream_states) and b_idx < len(stream_states[r]):
                        prev_st = stream_states[r][b_idx]
                    h_cand, st, surp, stats = blk(h_cand, role_ids=role_ids, block_state=prev_st, forced_region=forced_region)
                    if return_aux:
                        lp_states.append(st)
                        skipped_fracs.append(stats["obs_ffn_skipped_frac"])
                    if need_aux_tensors:
                        lp_surps.append(surp)
            if return_aux:
                new_stream_states.append(lp_states)
            if need_aux_tensors:
                surprises.append(torch.stack(lp_surps, dim=0).mean(dim=0))

            if self.loop_step_gates is not None:
                # Per-token progressive residual gate in (0, 1): prevents norm blow-up across iterations
                g_r = torch.sigmoid(self.loop_step_gates[r](self.final_norm(h_cand)))
                if return_aux:
                    loop_gate_means.append(float(g_r.detach().mean().item()))
                h_next = h + g_r * (h_cand - h)
            else:
                h_next = h_cand

            if use_ee:
                if r < loops - 1:
                    with torch.no_grad():
                        probe_norm = self.final_norm(h_next)
                        probe_logits = self.lm_head(probe_norm)
                        if self.fast_head is not None:
                            probe_logits = probe_logits + self.fast_head(probe_norm)
                        log_p = F.log_softmax(probe_logits, dim=-1)
                        ent = -(log_p.exp() * log_p).sum(dim=-1, keepdim=True)
                    newly_exited = (~exited) & (ent <= eff_ee)
                    h_final = torch.where(newly_exited, h_next, h_final)
                    exit_loops = torch.where(newly_exited, torch.full_like(exit_loops, float(r + 1)), exit_loops)
                    exited = exited | newly_exited
                    h = h_next
                    if bool(exited.all().item()):
                        # Preserve dormant higher-loop states with exact 0% decay when exiting early!
                        if stream_states is not None:
                            for r2 in range(r + 1, min(loops, len(stream_states))):
                                new_stream_states.append(stream_states[r2])
                        h = h_final
                        break
                else:
                    h_final = torch.where(exited, h_final, h_next)
                    h = h_final
            else:
                h = h_next

        h_norm = self.final_norm(h)
        ce_chunk = int(getattr(self.cfg, "ce_chunk_size", 0))
        use_chunked_ce = (
            (not return_logits)
            and (not return_aux)
            and (targets is not None)
            and (ce_chunk > 0)
            and (len(self.sleep_specialists) == 0)
            and (active_specialist_train_idx is None)
        )

        if use_chunked_ce:
            ce_loss = chunked_linear_cross_entropy(
                h_norm,
                self.lm_head.weight,
                targets,
                chunk_tokens=ce_chunk,
                fast_head=self.fast_head,
                ignore_index=-100,
            )
            loss = ce_loss
            if self.training and self.mtp_neck is not None and targets.shape[1] > 1:
                h_mtp = self.final_norm(h[:, :-1, :] + self.mtp_neck(h_norm[:, :-1, :]))
                mtp_loss = chunked_linear_cross_entropy(
                    h_mtp,
                    self.lm_head.weight,
                    targets[:, 1:],
                    chunk_tokens=ce_chunk,
                    fast_head=None,
                    ignore_index=-100,
                )
                loss = ce_loss + self.cfg.mtp_weight * mtp_loss
            if self.training:
                with torch.no_grad():
                    self.ema_token_loss.mul_(0.98).add_(0.02 * ce_loss.detach())
            return None, ce_loss if (not self.training) else loss

        base_logits = self.lm_head(h_norm)
        if self.fast_head is not None:
            base_logits = base_logits + self.fast_head(h_norm)

        logits = base_logits
        spec_gate_weights: List[torch.Tensor] = []

        # Strictly Causal Bayesian Specialist Gating!
        if len(self.sleep_specialists) > 0:
            mean_surp_seq = torch.stack(surprises, dim=0).mean(dim=0)  # (B, T, 1)
            if active_specialist_train_idx is not None:
                # Sleep training mode: train ONLY the targeted specialist's output logits directly!
                sp = self.sleep_specialists[active_specialist_train_idx]
                h_sp, _ = sp.forward_delta(h.detach(), mean_surp_seq.detach())
                logits = self.lm_head(h_sp)
            else:
                # Inference / Evaluation: each specialist earns its posterior weight STRICTLY from
                # causal log-evidence on ALREADY-OBSERVED input_ids (zero future peeking, zero forgetting!)
                best_w = torch.zeros((input_ids.shape[0], input_ids.shape[1], 1), dtype=base_logits.dtype, device=base_logits.device)
                best_spec_logits = base_logits
                for sp in self.sleep_specialists:
                    h_sp, _ = sp.forward_delta(h, mean_surp_seq)
                    sp_logits = self.lm_head(h_sp)
                    w_sp, _ = sp.compute_causal_gate(input_ids, base_logits, sp_logits)
                    spec_gate_weights.append(w_sp)
                    better = (w_sp > best_w).to(base_logits.dtype)
                    best_spec_logits = better * sp_logits + (1.0 - better) * best_spec_logits
                    best_w = torch.maximum(best_w, w_sp)
                # Blend in probability / logit space only where specialist beat base model causally!
                logits = (1.0 - best_w) * base_logits + best_w * best_spec_logits

        loss = None
        ce_loss = None
        if targets is not None:
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            loss = ce_loss
            if self.training and active_specialist_train_idx is None and self.mtp_neck is not None and targets.shape[1] > 1:
                h_mtp = self.final_norm(h[:, :-1, :] + self.mtp_neck(h_norm[:, :-1, :]))
                logits_t2 = self.lm_head(h_mtp)
                mtp_loss = F.cross_entropy(
                    logits_t2.reshape(-1, logits_t2.size(-1)),
                    targets[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                loss = ce_loss + self.cfg.mtp_weight * mtp_loss
            if self.training and active_specialist_train_idx is None:
                with torch.no_grad():
                    self.ema_token_loss.mul_(0.98).add_(0.02 * ce_loss.detach())

        if return_aux:
            mean_surp = torch.stack(surprises, dim=0).mean()
            mean_skip = sum(skipped_fracs) / max(len(skipped_fracs), 1)
            eff_avg_loops = float(exit_loops.mean().item()) if use_ee else float(loops_executed)
            return {
                "logits": logits,
                "loss": loss,
                "ce_loss": ce_loss,
                "mean_surprise": mean_surp,
                "loops_used": loops_executed,
                "effective_avg_loops": eff_avg_loops,
                "loop_gate_means": loop_gate_means,
                "obs_ffn_skipped_frac": mean_skip,
                "spec_gate_weights": spec_gate_weights,
                "stream_states": new_stream_states,
            }
        return logits, ce_loss if (not self.training and ce_loss is not None) else loss

    # ------------------------------------------------------------------
    # Role-Gated Online Plasticity ("边学边说边练" + TOOL_OBS Anti-Poisoning!)
    # ------------------------------------------------------------------
    def online_step_chunk(
        self,
        chunk_inputs: torch.Tensor,
        chunk_targets: torch.Tensor,
        role: RoleID = RoleID.THOUGHT,
        stream_states: Optional[List[List[TT1BlockState]]] = None,
        fast_lr: Optional[float] = None,
        fast_decay: Optional[float] = None,
        practice_steps: int = 3,
        allow_poison_unsafe: bool = False,
    ) -> Dict[str, object]:
        role_ids = torch.full_like(chunk_inputs, int(role))
        out = self.forward(
            chunk_inputs,
            targets=chunk_targets,
            role_ids=role_ids,
            stream_states=stream_states,
            return_aux=True,
        )
        eval_loss = float(out["ce_loss"].item())
        latent_surp = float(out["mean_surprise"].item())
        next_states = out["stream_states"]

        write_blocked = (role == RoleID.TOOL_OBS) and (not allow_poison_unsafe)
        pred_surprise_ratio = eval_loss / max(float(self.ema_token_loss.item()), 0.25)

        if write_blocked:
            return {
                "loss": eval_loss,
                "pred_surprise_ratio": pred_surprise_ratio,
                "latent_surprise": latent_surp,
                "lr_eff": 0.0,
                "write_protected": True,
                "obs_ffn_skipped_frac": out["obs_ffn_skipped_frac"],
                "stream_states": next_states,
            }

        with torch.no_grad():
            self.ema_token_loss.mul_(0.9).add_(0.1 * eval_loss)

        lr_base = fast_lr if fast_lr is not None else self.cfg.fast_lr
        decay = fast_decay if fast_decay is not None else self.cfg.fast_decay
        fast_params = self.fast_parameters()

        if pred_surprise_ratio <= 1.08:
            lr_eff = 0.0
            with torch.no_grad():
                for p in fast_params:
                    p.data.mul_(1.0 - 0.1 * decay)
        else:
            surp_gain = max(0.25, min(1.5, 0.5 + 0.5 * math.log1p(pred_surprise_ratio - 1.0) * (0.6 + latent_surp)))
            lr_eff = lr_base * surp_gain

        if fast_params and lr_eff > 0.0:
            n_updates = practice_steps if pred_surprise_ratio > 1.25 else max(1, practice_steps // 2)
            for step_idx in range(n_updates):
                cur_loss = out["ce_loss"] if step_idx == 0 else self.forward(
                    chunk_inputs,
                    targets=chunk_targets,
                    role_ids=role_ids,
                    stream_states=stream_states,
                    return_aux=True,
                )["ce_loss"]
                grads = torch.autograd.grad(cur_loss, fast_params, retain_graph=False, allow_unused=True)
                with torch.no_grad():
                    for p, g in zip(fast_params, grads):
                        if g is None:
                            continue
                        g_rms = g.pow(2).mean().sqrt().clamp(min=1e-6)
                        if step_idx == 0:
                            p.data.mul_(1.0 - decay)
                        p.data.add_(g / g_rms, alpha=-lr_eff)

        return {
            "loss": eval_loss,
            "pred_surprise_ratio": pred_surprise_ratio,
            "latent_surprise": latent_surp,
            "lr_eff": lr_eff,
            "write_protected": False,
            "obs_ffn_skipped_frac": out["obs_ffn_skipped_frac"],
            "stream_states": next_states,
        }

    # ------------------------------------------------------------------
    # Morphogenetic Growth: Sprout New Brain Regions / Experts / Sleep Specialists
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sprout_state_region(self) -> None:
        for blk in self.core_blocks:
            blk.state_regions.sprout_region()
        self.cfg.n_state_regions += 1

    @torch.no_grad()
    def sprout_ffn_expert(self) -> None:
        for blk in self.core_blocks:
            blk.ffn.sprout_expert()
        self.cfg.n_ffn_experts += 1

    @torch.no_grad()
    def sprout_sleep_specialist(self) -> CausalBayesianSpecialist:
        """Sprout a zero-eviction Causal Bayesian Sleep Specialist (strictly causal surprise gate!)."""
        device = self.embed.weight.device
        dtype = self.embed.weight.dtype
        spec = CausalBayesianSpecialist(
            d_model=self.cfg.d_model,
            d_state=max(48, self.cfg.d_state_per_region),
            d_ffn=max(96, self.cfg.d_ffn_expert),
            gate_rank=self.cfg.gate_rank,
        ).to(device=device, dtype=dtype)
        self.sleep_specialists.append(spec)
        return spec
