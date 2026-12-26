import math
from typing import List, Optional

import torch
from torch.optim import AdamW, Optimizer


def _has_native_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, use_bf16: bool = True) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Run Newton-Schulz in BF16 ONLY on GPUs with native BF16 Tensor Cores (A100/L4/H100/B200; never emulated T4!)
    if use_bf16 and G.is_cuda and _has_native_bf16():
        X = G.bfloat16()
    else:
        X = G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.015,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        use_bf16_ns: bool = True,
    ):
        super().__init__(
            params,
            dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay, ns_steps=ns_steps, use_bf16_ns=use_bf16_ns),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, mom, nest, wd, ns = group["lr"], group["momentum"], group["nesterov"], group["weight_decay"], group["ns_steps"]
            use_bf16_ns = group.get("use_bf16_ns", True)
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(mom).add_(g)
                upd = g.add(buf, alpha=mom) if nest else buf
                ortho = zeropower_via_newtonschulz5(upd, steps=ns, use_bf16=use_bf16_ns)
                scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * scale)
        return loss


class MuonAdamW:
    """Hybrid Muon + AdamW with exact momentum-preserving transfer across brain-region sprouting."""

    def __init__(
        self,
        model: torch.nn.Module,
        lr_muon: float = 0.015,
        lr_adam: float = 3.5e-3,
        weight_decay: float = 0.01,
        exclude_param_ids: Optional[set] = None,
        use_bf16_ns: bool = True,
    ):
        exclude_param_ids = exclude_param_ids or set()
        self.param_name_map = {}
        muon_p: List[torch.nn.Parameter] = []
        adam_p: List[torch.nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in exclude_param_ids:
                continue
            self.param_name_map[id(p)] = name
            is_special = ("embed" in name) or ("lm_head" in name) or ("router" in name)
            if p.ndim == 2 and not is_special and min(p.shape) >= 8:
                muon_p.append(p)
            else:
                adam_p.append(p)
        self.optimizers: List[Optimizer] = []
        if muon_p:
            self.optimizers.append(Muon(muon_p, lr=lr_muon, weight_decay=weight_decay, use_bf16_ns=use_bf16_ns))
        if adam_p:
            use_fused = all(p.is_cuda for p in adam_p)
            try:
                self.optimizers.append(AdamW(adam_p, lr=lr_adam, betas=(0.9, 0.95), weight_decay=weight_decay, fused=use_fused))
            except Exception:
                self.optimizers.append(AdamW(adam_p, lr=lr_adam, betas=(0.9, 0.95), weight_decay=weight_decay))

    @torch.no_grad()
    def copy_state_from(self, old_opt: "MuonAdamW") -> None:
        old_by_name = {}
        for opt in old_opt.optimizers:
            for p, st in opt.state.items():
                name = old_opt.param_name_map.get(id(p))
                if name is not None and st:
                    old_by_name[name] = st
        for opt in self.optimizers:
            for pg in opt.param_groups:
                for p in pg["params"]:
                    name = self.param_name_map.get(id(p))
                    if name not in old_by_name:
                        continue
                    new_st = {}
                    for k, v in old_by_name[name].items():
                        if isinstance(v, torch.Tensor) and v.ndim == p.ndim:
                            buf = torch.zeros_like(p)
                            slices = tuple(slice(0, min(a, b)) for a, b in zip(buf.shape, v.shape))
                            buf[slices] = v[slices]
                            new_st[k] = buf
                        elif isinstance(v, torch.Tensor) and v.ndim == 0:
                            new_st[k] = v.clone()
                        else:
                            new_st[k] = v
                    opt.state[p] = new_st

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_scale(self, scale: float, base_lrs: List[float]) -> None:
        for opt, base_lr in zip(self.optimizers, base_lrs):
            for pg in opt.param_groups:
                pg["lr"] = base_lr * scale
