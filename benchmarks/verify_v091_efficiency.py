"""tt-1-Base (v0.9.1) Memory & GPU Efficiency Optimization Verification Suite:
  [VERIFY 1] Zero-Sync O(log C) Binary-Tree Decay Builder Exactness (incl. exact d=0.0 & non-pow2 C)
  [VERIFY 2] Chunked Linear Cross-Entropy Exactness (Main + MTP + ignore_index=-100 + ModernTransformer)
  [VERIFY 3] Block + Scan Activation Checkpointing: Exact Grads & ZERO Double-Counting of router_bias / EMA
  [VERIFY 4] SparseSwiGLU Single-Sort Dispatch & End-to-End Colab Training Loop Smoke Test
"""

import copy
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tt1_base import (
    MuonAdamW,
    TT1Config,
    TT1Model,
    chunked_linear_cross_entropy,
    chunkwise_stable_gdn2_scan,
)
from tt1_base.baseline import ModernTransformer, TransformerConfig
from tt1_base.layers import SparseSwiGLU
from tt1_base.stable_gdn2 import _build_channelwise_decay_tensor


def verify_branchless_decay() -> None:
    print("=" * 80)
    print("[VERIFY 1] Branchless Zero-Sync Sign-Log-Cumsum Decay (signed, +/-1, exact d=0.0, odd C)")
    print("=" * 80)
    torch.manual_seed(7)
    for C in (1, 5, 16, 23):
        B, d_k = 3, 12
        # 1a. Signed decay with |d| >= 1e-3 (exact forward & exact backward!)
        d_mag = 0.05 + 0.95 * torch.rand(B, C, d_k)
        d_sgn = torch.where(torch.rand(B, C, d_k) > 0.5, 1.0, -1.0)
        d_raw = d_mag * d_sgn
        if C >= 5:
            d_raw[:, 0, 4:8] = -1.0
            d_raw[:, -1, 8:] = 1.0
        d1 = d_raw.clone().requires_grad_(True)
        d2 = d_raw.clone().requires_grad_(True)

        G_fast, gs_fast = _build_channelwise_decay_tensor(d1)
        gs_ref = torch.cumprod(d2, dim=1)
        eye_C = torch.eye(C)
        rows = []
        prev = torch.zeros((B, C, d_k))
        for i in range(C):
            cur = prev * d2[:, i : i + 1, :] + eye_C[i].view(1, C, 1)
            rows.append(cur)
            prev = cur
        G_ref = torch.stack(rows, dim=1)

        g_fast = torch.autograd.grad((G_fast ** 2).mean() + 0.5 * (gs_fast ** 2).mean(), d1)[0]
        g_ref = torch.autograd.grad((G_ref ** 2).mean() + 0.5 * (gs_ref ** 2).mean(), d2)[0]
        g_diff = (G_fast - G_ref).abs().max().item()
        gs_diff = (gs_fast - gs_ref).abs().max().item()
        dd_diff = (g_fast - g_ref).abs().max().item()

        # 1b. Exact d=0.0 zero-crossing: exact forward 0.0 & strictly finite NaN-free backward!
        d_zero = d_raw.clone()
        if C >= 5:
            d_zero[:, 2, :4] = 0.0
        dz = d_zero.clone().requires_grad_(True)
        Gz, gsz = _build_channelwise_decay_tensor(dz)
        gz = torch.autograd.grad((Gz ** 2).mean() + 0.5 * (gsz ** 2).mean(), dz)[0]
        gsz_ref = torch.cumprod(d_zero, dim=1)
        z_fwd_diff = (gsz - gsz_ref).abs().max().item()
        print(f"  C={C:2d} | Gamma diff={g_diff:.2e} | gs diff={gs_diff:.2e} | dd grad diff={dd_diff:.2e} | d=0 fwd diff={z_fwd_diff:.2e}")
        assert torch.isfinite(g_fast).all() and torch.isfinite(gz).all()
        assert g_diff < 1e-5 and gs_diff < 1e-5 and dd_diff < 1e-5 and z_fwd_diff < 1e-6
    print("  [PASS] Fast zero-sync branchless decay verified across signed decay & exact d=0.0!")


def verify_chunked_ce() -> None:
    print("\n" + "=" * 80)
    print("[VERIFY 2] Chunked Linear Cross-Entropy Exactness (TT1 + MTP + ModernTransformer)")
    print("=" * 80)
    torch.manual_seed(13)
    B, T, V = 3, 29, 97  # Prime T & V, non-divisible chunk=19!
    x = torch.randint(0, V, (B, T))
    y = torch.randint(0, V, (B, T))
    y[0, :4] = -100  # Verify ignore_index=-100 masking!

    # 2a. TT1Model (Main + MTP + fast_head)
    cfg_full = TT1Config(
        vocab_size=V, d_model=48, state_mode="stable_gdn2_3d",
        n_state_regions=4, top_k_state=2, delta_d_k=16, delta_d_v=16, delta_chunk_size=8,
        d_pinned=16, gate_rank=8, n_ffn_experts=4, top_k_ffn=2, d_ffn_shared=32, d_ffn_expert=24,
        n_core_layers=2, n_loops=2, max_loops=3, use_loop_gates=True, use_mtp=True,
        fast_rank=4, use_fast_weights=True, ce_chunk_size=0,
    )
    cfg_chunk = copy.deepcopy(cfg_full)
    cfg_chunk.ce_chunk_size = 19

    m_full = TT1Model(cfg_full)
    m_chunk = TT1Model(cfg_chunk)
    # Give fast_head non-zero B so fast_head gradient path is also verified!
    with torch.no_grad():
        m_full.fast_head.B.normal_(0.0, 0.05)
    m_chunk.load_state_dict(m_full.state_dict())

    m_full.train()
    m_chunk.train()
    _, loss_full = m_full(x, targets=y, return_logits=True)
    logits_c, loss_chunk = m_chunk(x, targets=y, return_logits=False)
    assert logits_c is None, "Expected logits=None when return_logits=False + chunked CE!"

    loss_full.backward()
    loss_chunk.backward()

    l_diff = abs(loss_full.item() - loss_chunk.item())
    max_g_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_chunk.named_parameters()):
        assert n1 == n2
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"Grad None mismatch on {n1}"
        max_g_diff = max(max_g_diff, (p1.grad - p2.grad).abs().max().item())
    print(f"  TT1Model (Main+MTP+FastHead) | loss diff={l_diff:.2e} | max param grad diff={max_g_diff:.2e}")
    assert l_diff < 1e-6 and max_g_diff < 1e-5

    # 2b. ModernTransformer
    tf_full = TransformerConfig(vocab_size=V, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, d_ffn=96, ce_chunk_size=0)
    tf_chunk = copy.deepcopy(tf_full)
    tf_chunk.ce_chunk_size = 19
    t1 = ModernTransformer(tf_full)
    t2 = ModernTransformer(tf_chunk)
    t2.load_state_dict(t1.state_dict())

    _, tl1 = t1(x, targets=y, return_logits=True)
    tlogits2, tl2 = t2(x, targets=y, return_logits=False)
    assert tlogits2 is None
    tl1.backward()
    tl2.backward()
    tl_diff = abs(tl1.item() - tl2.item())
    tg_diff = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(t1.parameters(), t2.parameters()))
    print(f"  ModernTransformer            | loss diff={tl_diff:.2e} | max param grad diff={tg_diff:.2e}")
    assert tl_diff < 1e-6 and tg_diff < 1e-5
    print("  [PASS] Chunked Linear Cross-Entropy matches full logits & gradients exactly!")


def verify_activation_checkpointing() -> None:
    print("\n" + "=" * 80)
    print("[VERIFY 3] Block + Scan Activation Checkpointing (Exact Grads & Zero Double-Counting)")
    print("=" * 80)
    torch.manual_seed(29)
    B, T, V = 2, 32, 64
    x = torch.randint(0, V, (B, T))
    y = torch.randint(0, V, (B, T))

    cfg_base = TT1Config(
        vocab_size=V, d_model=48, state_mode="stable_gdn2_3d",
        n_state_regions=4, top_k_state=2, delta_d_k=16, delta_d_v=16, delta_chunk_size=8,
        d_pinned=16, gate_rank=8, n_ffn_experts=4, top_k_ffn=2, d_ffn_shared=32, d_ffn_expert=24,
        n_core_layers=2, n_loops=2, max_loops=3, use_loop_gates=True, use_mtp=True,
        grad_checkpointing=False, scan_checkpoint_chunks=False, ce_chunk_size=16,
    )
    cfg_ckpt = copy.deepcopy(cfg_base)
    cfg_ckpt.grad_checkpointing = True
    cfg_ckpt.scan_checkpoint_chunks = True

    m_base = TT1Model(cfg_base)
    m_ckpt = TT1Model(cfg_ckpt)
    m_ckpt.load_state_dict(m_base.state_dict())

    m_base.train()
    m_ckpt.train()
    _, l_base = m_base(x, targets=y, return_logits=False)
    _, l_ckpt = m_ckpt(x, targets=y, return_logits=False)
    l_base.backward()
    l_ckpt.backward()

    l_diff = abs(l_base.item() - l_ckpt.item())
    max_g_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_base.named_parameters(), m_ckpt.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        max_g_diff = max(max_g_diff, (p1.grad - p2.grad).abs().max().item())

    # Critical check: router_bias & ema_err_norm must NOT double-update under checkpoint recomputation!
    max_buf_diff = 0.0
    for (n1, b1), (n2, b2) in zip(m_base.named_buffers(), m_ckpt.named_buffers()):
        assert n1 == n2
        max_buf_diff = max(max_buf_diff, (b1 - b2).abs().max().item())

    print(f"  Loss diff={l_diff:.2e} | Max grad diff={max_g_diff:.2e} | Max buffer(router_bias/EMA) diff={max_buf_diff:.2e}")
    assert l_diff < 1e-6 and max_g_diff < 1e-5 and max_buf_diff < 1e-7
    print("  [PASS] Block + Scan Checkpointing produces exact grads and ZERO double buffer updates!")


def verify_sparse_swiglu_and_colab_smoke() -> None:
    print("\n" + "=" * 80)
    print("[VERIFY 4] SparseSwiGLU Single-Sort Dispatch & Colab Training Smoke Test")
    print("=" * 80)
    torch.manual_seed(99)
    ffn = SparseSwiGLU(d_model=32, d_shared=24, d_expert=16, n_experts=6, top_k=2)
    ffn.eval()  # freeze router_bias for exact comparison
    x1 = torch.randn(3, 17, 32, requires_grad=True)
    y_fast = ffn(x1)
    g_fast = torch.autograd.grad((y_fast ** 2).mean(), x1)[0]

    # Direct per-token reference
    x2 = x1.detach().clone().requires_grad_(True)
    out_ref = ffn.shared(x2)
    flat_x = x2.reshape(-1, 32)
    raw = ffn.router(flat_x)
    _, idx = torch.topk(raw + ffn.router_bias.view(1, -1), k=2, dim=-1)
    w = F.softmax(torch.gather(raw, -1, idx), dim=-1)
    routed_ref = torch.zeros_like(flat_x)
    for n in range(flat_x.size(0)):
        for k in range(2):
            routed_ref[n] = routed_ref[n] + w[n, k] * ffn.experts[int(idx[n, k].item())](flat_x[n : n + 1]).squeeze(0)
    y_ref = out_ref + routed_ref.view_as(x2)
    g_ref = torch.autograd.grad((y_ref ** 2).mean(), x2)[0]

    fwd_diff = (y_fast - y_ref).abs().max().item()
    bwd_diff = (g_fast - g_ref).abs().max().item()
    print(f"  SparseSwiGLU dispatch | fwd diff={fwd_diff:.2e} | bwd diff={bwd_diff:.2e}")
    assert fwd_diff < 1e-5 and bwd_diff < 1e-5

    # End-to-end Colab train_one_model smoke test with grad_checkpoint + scan_checkpoint + ce_chunk_size!
    from types import SimpleNamespace
    from colab.train_tt1_colab import train_one_model

    with tempfile.TemporaryDirectory() as tmpdir:
        rng = np.random.default_rng(7)
        toks = rng.integers(0, 128, size=(20000,), dtype=np.uint16)
        train_path = os.path.join(tmpdir, "train.bin")
        val_path = os.path.join(tmpdir, "val.bin")
        toks[:16000].tofile(train_path)
        toks[16000:].tofile(val_path)
        train_mm = np.memmap(train_path, dtype=np.uint16, mode="r")
        val_mm = np.memmap(val_path, dtype=np.uint16, mode="r")

        p = dict(seq_len=32, micro_batch=4, grad_accum=2, total_steps=4)
        args = SimpleNamespace(
            lr_muon=0.015, lr_adam=3e-3, enable_growth=False, resume=False,
            save_dir=tmpdir, steps=4, max_minutes=0.0, loop_curriculum_frac=0.5,
            eval_every=2, compile=False,
        )
        cfg = TT1Config(
            vocab_size=128, d_model=48, state_mode="stable_gdn2_3d",
            n_state_regions=4, top_k_state=2, delta_d_k=16, delta_d_v=16, delta_chunk_size=8,
            d_pinned=16, gate_rank=8, n_ffn_experts=4, top_k_ffn=2, d_ffn_shared=32, d_ffn_expert=24,
            n_core_layers=2, n_loops=2, max_loops=3, use_loop_gates=True, use_mtp=True,
            grad_checkpointing=True, scan_checkpoint_chunks=True, ce_chunk_size=32,
        )
        res = train_one_model("smoke_v091", TT1Model(cfg), train_mm, val_mm, p, args, torch.device("cpu"), torch.float32)
        assert len(res["history"]) >= 2 and all(np.isfinite(h["val_loss"]) for h in res["history"])
    print("  [PASS] SparseSwiGLU & Colab v0.9.1 smoke test passed cleanly!")


if __name__ == "__main__":
    verify_branchless_decay()
    verify_chunked_ce()
    verify_activation_checkpointing()
    verify_sparse_swiglu_and_colab_smoke()
    print("\nALL 4 v0.9.1 GPU MEMORY & EFFICIENCY VERIFICATIONS PASSED!")
