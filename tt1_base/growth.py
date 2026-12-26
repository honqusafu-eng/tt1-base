from dataclasses import dataclass
from typing import Callable, List, Optional

from .model import TT1Model


@dataclass
class SproutEvent:
    step: int
    action: str
    detail: str
    total_before: int
    total_after: int
    active_before: int
    active_after: int
    loss_ema: float


class BrainGrowthController:
    """Morphogenetic Growth Controller for tt-1-Base (v0.5):
    Instead of widening dense layers (which slows down inference forever),
    sprouts new Sparse State Brain Regions and Sparse FFN Experts on surprise plateau:
      -> Total knowledge capacity GROWS while per-token active FLOPs stay CONSTANT!
    """

    def __init__(
        self,
        model: TT1Model,
        max_total_params: int = 1_000_000,
        window: int = 30,
        min_rel_improve: float = 0.025,
        cooldown: int = 75,
        max_state_regions: int = 12,
        max_ffn_experts: int = 12,
    ):
        self.model = model
        self.max_total_params = max_total_params
        self.window = window
        self.min_rel_improve = min_rel_improve
        self.cooldown = cooldown
        self.max_state_regions = max_state_regions
        self.max_ffn_experts = max_ffn_experts

        self.loss_history: List[float] = []
        self.last_sprout_step: int = -cooldown
        self.cycle_idx: int = 0
        self.events: List[SproutEvent] = []

    def _estimate_delta(self, action: str) -> int:
        n_layers = len(self.model.core_blocks)
        if action == "state_region":
            per = sum(p.numel() for p in self.model.core_blocks[0].state_regions.regions[0].parameters())
            return n_layers * (per + self.model.cfg.d_model)
        if action == "ffn_expert":
            per = sum(p.numel() for p in self.model.core_blocks[0].ffn.experts[0].parameters())
            return n_layers * (per + self.model.cfg.d_model)
        return 0

    def step(
        self,
        global_step: int,
        loss: float,
        rebuild_optimizer_fn: Optional[Callable[[TT1Model], object]] = None,
    ) -> Optional[SproutEvent]:
        self.loss_history.append(loss)
        if len(self.loss_history) < 2 * self.window:
            return None
        if (global_step - self.last_sprout_step) < self.cooldown:
            return None

        prev_mean = sum(self.loss_history[-2 * self.window : -self.window]) / self.window
        curr_mean = sum(self.loss_history[-self.window :]) / self.window
        rel_improve = (prev_mean - curr_mean) / max(prev_mean, 1e-6)
        if rel_improve >= self.min_rel_improve or curr_mean <= 0.05:
            return None

        counts_before = self.model.count_parameters()
        schedule = ["state_region", "ffn_expert"]
        chosen = None
        for offset in range(len(schedule)):
            cand = schedule[(self.cycle_idx + offset) % len(schedule)]
            if cand == "state_region" and self.model.cfg.n_state_regions >= self.max_state_regions:
                continue
            if cand == "ffn_expert" and self.model.cfg.n_ffn_experts >= self.max_ffn_experts:
                continue
            if counts_before["total"] + self._estimate_delta(cand) <= self.max_total_params:
                chosen = cand
                self.cycle_idx = (self.cycle_idx + offset + 1) % len(schedule)
                break

        if chosen is None:
            return None

        if chosen == "state_region":
            self.model.sprout_state_region()
            detail = f"n_state_regions -> {self.model.cfg.n_state_regions}"
        else:
            self.model.sprout_ffn_expert()
            detail = f"n_ffn_experts -> {self.model.cfg.n_ffn_experts}"

        counts_after = self.model.count_parameters()
        self.last_sprout_step = global_step
        if rebuild_optimizer_fn is not None:
            rebuild_optimizer_fn(self.model)

        ev = SproutEvent(
            step=global_step,
            action=chosen,
            detail=detail,
            total_before=counts_before["total"],
            total_after=counts_after["total"],
            active_before=counts_before["active_1loop"],
            active_after=counts_after["active_1loop"],
            loss_ema=curr_mean,
        )
        self.events.append(ev)
        return ev
