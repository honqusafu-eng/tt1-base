"""tt-1-Base (v0.7) Block-Sparse 3D Technical Verification Suite:
  [TEST 0] Exactness: Division-Free Chunkwise 2D Delta Scan Fwd/Bwd, 0.00e+00 3D Sprouting & Dormant Zero-Decay
  [TEST 1] Arena #1: 100% Pure Internal (ZERO External Lookup) MQAR Needle-in-a-Haystack
           -> 1D (v0.6) vs Block-Sparse 3D (v0.7) vs ModernTransformer (+ 2x Gap Extrapolation!)
  [TEST 2] Arena #2: 3D Dual-Scope Context-Conditioned Variable Binding ((Scope A/B, var) -> val)
           -> Tests true 3D (Context x Entity -> Value) binding without overwrite!
  [TEST 3] Arena #3: Real TinyShakespeare Pure From-Scratch + 4x Length Extrapolation
           -> Block-Sparse 3D (v0.7) vs ModernTransformer
"""

import math
import os
import sys
import time
from typing import Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/antigravity/tt1_base")
sys.path.insert(0, "/home/antigravity/evofield")

from tt1_base import MuonAdamW, RoleID, TT1Config, TT1Model, chunkwise_delta_scan
from tt1_base.baseline import ModernTransformer, TransformerConfig


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)


# =====================================================================
# TEST 0: Exactness of Chunkwise 2D Delta Scan, 3D Sprouting & Dormancy
# =====================================================================
def test_3d_exactness() -> None:
    print("=" * 78)
    print("[TEST 0] Block-Sparse 3D Mathematical Exactness (Fwd/Bwd, Sprouting, Dormancy)")
    print("=" * 78)
    set_seed(0)
    B, T, dk, dv = 2, 53, 16, 16  # Non-multiple of chunk_size=16 to test tail handling!
    q = F.normalize(torch.randn(B, T, dk), dim=-1)
    k = F.normalize(torch.randn(B, T, dk), dim=-1)
    v = torch.randn(B, T, dv)
    alpha = torch.sigmoid(torch.randn(B, T)) * 0.99
    beta = torch.sigmoid(torch.randn(B, T)) * 1.5
    # Inject exact dormancy window (alpha=1.0, beta=0.0) + negative sign flip!
    alpha[:, 14:25] = 1.0
    beta[:, 14:25] = 0.0
    alpha[:, 30] = -0.95
    S0 = torch.randn(B, dk, dv) * 0.3

    q1, k1, v1, a1, b1, s1 = [t.clone().requires_grad_(True) for t in (q, k, v, alpha, beta, S0)]
    q2, k2, v2, a2, b2, s2 = [t.clone().requires_grad_(True) for t in (q, k, v, alpha, beta, S0)]

    out_c, S_c = chunkwise_delta_scan(q1, k1, v1, a1, b1, S0=s1, chunk_size=16)

    # Exact naive sequential recurrence
    S = s2
    outs = []
    for t in range(T):
        at = a2[:, t].view(B, 1, 1)
        bt = b2[:, t].view(B, 1, 1)
        kt = k2[:, t]
        vt = v2[:, t]
        qt = q2[:, t]
        S_dec = at * S
        pred = torch.einsum("bk,bkv->bv", kt, S_dec)
        delta = vt - pred
        S = S_dec + bt * torch.einsum("bk,bv->bkv", kt, delta)
        outs.append(torch.einsum("bk,bkv->bv", qt, S))
    out_r = torch.stack(outs, dim=1)
    S_r = S

    fwd_o = float((out_c - out_r).abs().max().item())
    fwd_s = float((S_c - S_r).abs().max().item())

    wo = torch.randn_like(out_r)
    ws = torch.randn_like(S_r)
    ((out_c * wo).sum() + (S_c * ws).sum()).backward()
    ((out_r * wo).sum() + (S_r * ws).sum()).backward()

    grad_diffs = {
        "dq": float((q1.grad - q2.grad).abs().max().item()),
        "dk": float((k1.grad - k2.grad).abs().max().item()),
        "dv": float((v1.grad - v2.grad).abs().max().item()),
        "dalpha": float((a1.grad - a2.grad).abs().max().item()),
        "dbeta": float((b1.grad - b2.grad).abs().max().item()),
        "dS0": float((s1.grad - s2.grad).abs().max().item()),
    }
    print(f"  Chunkwise WY vs Exact Sequential | out diff={fwd_o:.2e}, S_last diff={fwd_s:.2e}")
    print("  Autograd max |diff|              |", ", ".join(f"{k}={v:.2e}" for k, v in grad_diffs.items()))
    assert fwd_o < 1e-4 and fwd_s < 1e-4 and max(grad_diffs.values()) < 1e-3

    # Test 0.00e+00 3D-slice sprouting, O(1) streaming equivalence, and 0.00% dormant 2D-slice decay
    cfg = TT1Config(
        vocab_size=64, d_model=64, state_mode="block_sparse_3d",
        n_state_regions=4, top_k_state=2, delta_d_k=16, delta_d_v=16, delta_chunk_size=16,
        d_pinned=16, gate_rank=8, n_ffn_experts=4, top_k_ffn=2, d_ffn_shared=48, d_ffn_expert=32,
        n_core_layers=2, n_loops=2, max_loops=3, fast_rank=4, use_mtp=False,
    )
    m = TT1Model(cfg)
    m.eval()
    x = torch.randint(0, 64, (2, 48))
    with torch.no_grad():
        base_l, _ = m(x)
        m.sprout_state_region()
        sprout_l, _ = m(x)
        sprout_diff = float((sprout_l - base_l).abs().max().item())

        # O(1) chunked streaming equivalence (1 loop)
        xs = torch.randint(0, 64, (2, 48))
        full = m(xs, n_loops=1, return_aux=True)
        p1 = m(xs[:, :24], n_loops=1, return_aux=True)
        p2 = m(xs[:, 24:], n_loops=1, stream_states=p1["stream_states"], return_aux=True)
        stream_diff = float((full["logits"] - torch.cat([p1["logits"], p2["logits"]], dim=1)).abs().max().item())

        # Dormant 2D slice 0.00% decay over 1,000 intervening tokens in Region #1
        out0 = m(torch.randint(0, 64, (1, 32)), n_loops=1, forced_region=0, return_aux=True)
        st = out0["stream_states"]
        S0_reg0 = st[0][0].field_state.region_states[0].clone()
        for _ in range(10):
            st = m(torch.randint(0, 64, (1, 100)), n_loops=1, stream_states=st, forced_region=1, return_aux=True)["stream_states"]
        dormant_drift = float((st[0][0].field_state.region_states[0] - S0_reg0).abs().max().item())

    print(f"  3D-Slice Sprout (+1 2D matrix)   | max |diff| = {sprout_diff:.2e}  [PASS]")
    print(f"  O(1) 3D Streaming Equivalence    | max |diff| = {stream_diff:.2e}  [PASS]")
    print(f"  Dormant 2D Slice (1,000 toks)    | max |drift|= {dormant_drift:.2e}  (100.000% PRESERVED!)")
    assert sprout_diff < 1e-5 and stream_diff < 1e-4 and dormant_drift == 0.0


# =====================================================================
# TEST 1: 100% Pure Internal MQAR (ZERO External Retrieval!)
# =====================================================================
def generate_mqar_batch(
    batch_size: int,
    n_pairs: int = 10,
    gap_len: int = 16,
    n_keys: int = 24,
    n_vals: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure Internal Multi-Query Associative Recall (大海捞针):
    Layout: [k_1, v_1, ..., k_P, v_P] + [gap_len random noise tokens] + [SEP, q_1, a_1, SEP, q_2, a_2, ...]
    Loss & accuracy are evaluated ONLY on the exact recalled answers a_1..a_P (ignore_index=-100 elsewhere)!
    Vocab:
      0..n_keys-1                 : keys
      n_keys..n_keys+n_vals-1     : values
      n_keys+n_vals..+15          : distractor noise tokens
      n_keys+n_vals+16            : QUERY_SEP token
    """
    noise_start = n_keys + n_vals
    sep_tok = noise_start + 16
    seq_len = 2 * n_pairs + gap_len + 3 * n_pairs
    seq = torch.zeros((batch_size, seq_len), dtype=torch.long)
    targets = torch.full((batch_size, seq_len - 1), -100, dtype=torch.long)

    for b in range(batch_size):
        keys = torch.randperm(n_keys)[:n_pairs]
        vals = n_keys + torch.randint(0, n_vals, (n_pairs,))
        pos = 0
        for i in range(n_pairs):
            seq[b, pos] = keys[i]
            seq[b, pos + 1] = vals[i]
            pos += 2
        if gap_len > 0:
            seq[b, pos : pos + gap_len] = noise_start + torch.randint(0, 16, (gap_len,))
            pos += gap_len
        q_order = torch.randperm(n_pairs)
        for qi in q_order:
            seq[b, pos] = sep_tok
            seq[b, pos + 1] = keys[qi]
            seq[b, pos + 2] = vals[qi]
            # Input at pos+1 is keys[qi], its next-token target at index pos+1 is vals[qi]!
            targets[b, pos + 1] = vals[qi]
            pos += 3

    return seq[:, :-1], targets


def test_pure_internal_mqar() -> None:
    print("\n" + "=" * 78)
    print("[TEST 1] Arena #1: 100% Pure Internal MQAR (ZERO External Retrieval!)")
    print("         10 random Key->Value needles + distractor gap -> recall ALL 10!")
    print("=" * 78)
    set_seed(101)
    vocab = 24 + 24 + 16 + 1  # 65

    cfg_1d = TT1Config(
        vocab_size=vocab, d_model=96, state_mode="1d",
        n_state_regions=4, top_k_state=2, d_state_per_region=48, d_pinned=16, gate_rank=16,
        n_ffn_experts=4, top_k_ffn=2, d_ffn_shared=64, d_ffn_expert=48,
        n_core_layers=2, n_loops=2, max_loops=2, fast_rank=0, use_fast_weights=False, use_mtp=False,
    )
    cfg_3d = TT1Config(
        vocab_size=vocab, d_model=96, state_mode="block_sparse_3d",
        n_state_regions=4, top_k_state=2, delta_d_k=32, delta_d_v=32, delta_chunk_size=32,
        d_pinned=16, gate_rank=16, n_ffn_experts=4, top_k_ffn=2, d_ffn_shared=64, d_ffn_expert=48,
        n_core_layers=2, n_loops=2, max_loops=2, fast_rank=0, use_fast_weights=False, use_mtp=False,
    )
    cfg_tf = TransformerConfig(
        vocab_size=vocab, d_model=96, n_layers=3, n_heads=4, n_kv_heads=2, d_ffn=192, max_seq_len=512
    )

    m_1d = TT1Model(cfg_1d)
    m_3d = TT1Model(cfg_3d)
    m_tf = ModernTransformer(cfg_tf)

    print(f"  tt-1-Base v0.6 (1D Vector)      : {m_1d.count_parameters()['active_1loop']:,} active / {m_1d.count_parameters()['total']:,} total")
    print(f"  tt-1-Base v0.7 (Block-Sparse 3D): {m_3d.count_parameters()['active_1loop']:,} active / {m_3d.count_parameters()['total']:,} total (4x 32x32 Delta matrices, O(1) mem!)")
    print(f"  ModernTransformer (RoPE+GQA)    : {m_tf.count_parameters():,} active (O(N) KV Cache)")

    opt_1d = MuonAdamW(m_1d, lr_muon=0.015, lr_adam=4e-3, weight_decay=0.0)
    opt_3d = MuonAdamW(m_3d, lr_muon=0.015, lr_adam=4e-3, weight_decay=0.0)
    opt_tf = MuonAdamW(m_tf, lr_muon=0.015, lr_adam=4e-3, weight_decay=0.0)

    def eval_acc(model, gap_len: int) -> float:
        model.eval()
        with torch.no_grad():
            vx, vy = generate_mqar_batch(48, n_pairs=10, gap_len=gap_len)
            logits, _ = model(vx)
            mask = (vy != -100)
            preds = logits.argmax(-1)[mask]
            return float((preds == vy[mask]).float().mean().item() * 100.0)

    steps = 200
    t0 = time.time()
    for step in range(1, steps + 1):
        bx, by = generate_mqar_batch(24, n_pairs=10, gap_len=16)
        for m, opt in ((m_1d, opt_1d), (m_3d, opt_3d), (m_tf, opt_tf)):
            m.train()
            opt.zero_grad()
            _, loss = m(bx, targets=by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        if step in (80, 140, steps):
            a1 = eval_acc(m_1d, 16)
            a3 = eval_acc(m_3d, 16)
            at = eval_acc(m_tf, 16)
            print(f"  Step {step:3d}/{steps} | MQAR Recall (gap=16): 1D={a1:5.1f}% | Block-Sparse 3D={a3:5.1f}% | Transformer={at:5.1f}%")
    print(f"  Training time: {time.time() - t0:.1f}s")

    print("  [Gap Extrapolation (Trained at gap=16 -> Tested at gap=16 / 64 / 160!)]")
    for gap in (16, 64, 160):
        a1 = eval_acc(m_1d, gap)
        a3 = eval_acc(m_3d, gap)
        at = eval_acc(m_tf, gap)
        print(f"    gap={gap:3d} noise toks -> 1D(v0.6): {a1:5.1f}% | Block-Sparse 3D(v0.7): {a3:5.1f}% | Transformer: {at:5.1f}%")


# =====================================================================
# TEST 2: True 3D Triplet Recall: Dual-Scope Context-Conditioned Variables
# =====================================================================
def generate_dual_scope_batch(batch_size: int, n_vars: int = 5, gap: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    SCOPE_A, SCOPE_B, Q_A, Q_B = 36, 37, 38, 39
    seq_len = (1 + 2 * n_vars) * 2 + 2 * gap + (3 * n_vars) * 2
    seq = torch.zeros((batch_size, seq_len), dtype=torch.long)
    tgt = torch.full((batch_size, seq_len - 1), -100, dtype=torch.long)

    for b in range(batch_size):
        vs = torch.randperm(8)[:n_vars]
        vals_a = 8 + torch.randint(0, 16, (n_vars,))
        vals_b = 8 + ((vals_a - 8 + torch.randint(1, 16, (n_vars,))) % 16)
        pos = 0
        seq[b, pos] = SCOPE_A; pos += 1
        for i in range(n_vars):
            seq[b, pos] = vs[i]; seq[b, pos + 1] = vals_a[i]; pos += 2
        seq[b, pos : pos + gap] = 24 + torch.randint(0, 12, (gap,)); pos += gap

        seq[b, pos] = SCOPE_B; pos += 1
        for i in range(n_vars):
            seq[b, pos] = vs[i]; seq[b, pos + 1] = vals_b[i]; pos += 2
        seq[b, pos : pos + gap] = 24 + torch.randint(0, 12, (gap,)); pos += gap

        q_list = [(Q_A, vs[i], vals_a[i]) for i in range(n_vars)] + [(Q_B, vs[i], vals_b[i]) for i in range(n_vars)]
        perm = torch.randperm(len(q_list))
        for idx in perm:
            q_tok, k_tok, v_tok = q_list[int(idx)]
            seq[b, pos] = q_tok
            seq[b, pos + 1] = k_tok
            seq[b, pos + 2] = v_tok
            tgt[b, pos + 1] = v_tok
            pos += 3
    return seq[:, :-1], tgt


def test_dual_scope_3d_binding() -> None:
    print("\n" + "=" * 78)
    print("[TEST 2] Arena #2: 3D Dual-Scope Variable Binding ((Scope A/B, Var) -> Val)")
    print("         Same vars get DIFFERENT values in Scope A vs B -> tests zero overwrite!")
    print("=" * 78)
    set_seed(202)
    vocab = 40

    cfg_1d = TT1Config(
        vocab_size=vocab, d_model=96, state_mode="1d",
        n_state_regions=4, top_k_state=2, d_state_per_region=48, d_pinned=16, gate_rank=16,
        n_ffn_experts=4, top_k_ffn=2, d_ffn_shared=64, d_ffn_expert=48,
        n_core_layers=2, n_loops=2, max_loops=2, fast_rank=0, use_fast_weights=False, use_mtp=False,
    )
    cfg_3d = TT1Config(
        vocab_size=vocab, d_model=96, state_mode="block_sparse_3d",
        n_state_regions=4, top_k_state=2, delta_d_k=32, delta_d_v=32, delta_chunk_size=32,
        d_pinned=16, gate_rank=16, n_ffn_experts=4, top_k_ffn=2, d_ffn_shared=64, d_ffn_expert=48,
        n_core_layers=2, n_loops=2, max_loops=2, fast_rank=0, use_fast_weights=False, use_mtp=False,
    )
    cfg_tf = TransformerConfig(
        vocab_size=vocab, d_model=96, n_layers=3, n_heads=4, n_kv_heads=2, d_ffn=192, max_seq_len=512
    )
    m_1d, m_3d, m_tf = TT1Model(cfg_1d), TT1Model(cfg_3d), ModernTransformer(cfg_tf)
    o1 = MuonAdamW(m_1d, lr_muon=0.015, lr_adam=4e-3, weight_decay=0.0)
    o3 = MuonAdamW(m_3d, lr_muon=0.015, lr_adam=4e-3, weight_decay=0.0)
    ot = MuonAdamW(m_tf, lr_muon=0.015, lr_adam=4e-3, weight_decay=0.0)

    def eval_acc(model, gap: int) -> float:
        model.eval()
        with torch.no_grad():
            vx, vy = generate_dual_scope_batch(48, n_vars=5, gap=gap)
            logits, _ = model(vx)
            mask = (vy != -100)
            return float((logits.argmax(-1)[mask] == vy[mask]).float().mean().item() * 100.0)

    steps = 180
    t0 = time.time()
    for step in range(1, steps + 1):
        bx, by = generate_dual_scope_batch(24, n_vars=5, gap=12)
        for m, opt in ((m_1d, o1), (m_3d, o3), (m_tf, ot)):
            m.train()
            opt.zero_grad()
            _, loss = m(bx, targets=by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        if step in (90, steps):
            print(f"  Step {step:3d}/{steps} | Dual-Scope (gap=12): 1D={eval_acc(m_1d, 12):5.1f}% | Block-Sparse 3D={eval_acc(m_3d, 12):5.1f}% | Transformer={eval_acc(m_tf, 12):5.1f}%")
    print(f"  Training time: {time.time() - t0:.1f}s")
    for gap in (12, 48, 96):
        print(f"    gap={gap:2d} -> 1D(v0.6): {eval_acc(m_1d, gap):5.1f}% | Block-Sparse 3D(v0.7): {eval_acc(m_3d, gap):5.1f}% | Transformer: {eval_acc(m_tf, gap):5.1f}%")


# =====================================================================
# TEST 3: Real TinyShakespeare Verification (Block-Sparse 3D vs Transformer)
# =====================================================================
def test_shakespeare_3d() -> None:
    print("\n" + "=" * 78)
    print("[TEST 3] Arena #3: Real TinyShakespeare (Block-Sparse 3D v0.7 vs ModernTransformer)")
    print("=" * 78)
    with open("/home/antigravity/evofield/data/tinyshakespeare.txt", "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(list(set(text)))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(0.9 * len(ids))
    train_data, val_data = ids[:split], ids[split:]

    set_seed(42)
    cfg_3d = TT1Config(
        vocab_size=len(chars), d_model=128, state_mode="block_sparse_3d",
        n_state_regions=6, top_k_state=2, delta_d_k=32, delta_d_v=32, delta_chunk_size=32,
        d_pinned=32, gate_rank=16, n_ffn_experts=6, top_k_ffn=2, d_ffn_shared=96, d_ffn_expert=64,
        n_core_layers=2, n_loops=2, max_loops=3, fast_rank=8, use_fast_weights=True, use_mtp=True,
    )
    cfg_tf = TransformerConfig(
        vocab_size=len(chars), d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, d_ffn=256, max_seq_len=1024
    )
    m3 = TT1Model(cfg_3d)
    mt = ModernTransformer(cfg_tf)
    c3 = m3.count_parameters()
    print(f"  Params | tt-1-Base v0.7 (3D): {c3['active_1loop']:,} active / {c3['total']:,} total | Transformer: {mt.count_parameters():,} active")

    base_lrs = [0.015, 3.5e-3]
    fast_ids = {id(p) for p in m3.fast_parameters()}
    o3 = MuonAdamW(m3, lr_muon=base_lrs[0], lr_adam=base_lrs[1], exclude_param_ids=fast_ids)
    ot = MuonAdamW(mt, lr_muon=base_lrs[0], lr_adam=base_lrs[1])

    def get_b(data, bs, sl, gen):
        ix = torch.randint(0, len(data) - sl - 1, (bs,), generator=gen)
        return torch.stack([data[i : i + sl] for i in ix]), torch.stack([data[i + 1 : i + sl + 1] for i in ix])

    @torch.no_grad()
    def eval_v(m, sl, nb=8, bs=12):
        m.eval()
        g = torch.Generator().manual_seed(999)
        ls = [float(m(*get_b(val_data, bs, sl, g))[1].item()) for _ in range(nb)]
        m.train()
        return sum(ls) / len(ls)

    steps = 160
    g = torch.Generator().manual_seed(2026)
    t0 = time.time()
    for step in range(1, steps + 1):
        bx, by = get_b(train_data, 16, 128, g)
        prog = max(0.0, (step - 15) / max(1, steps - 15))
        scale = (step / 15.0) if step <= 15 else (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for m, opt in ((m3, o3), (mt, ot)):
            m.train()
            opt.set_lr_scale(scale, base_lrs)
            opt.zero_grad()
            _, l = m(bx, targets=by)
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        if step in (80, steps):
            v3, vt = eval_v(m3, 128), eval_v(mt, 128)
            print(f"  Step {step:3d}/{steps} | Val Loss -> Block-Sparse 3D(v0.7): {v3:.4f} (PPL {math.exp(v3):5.2f}) | Transformer: {vt:.4f} (PPL {math.exp(vt):5.2f})")
    print(f"  Training time: {time.time() - t0:.1f}s")
    print("  [Real Shakespeare 4x Length Extrapolation (Trained @ 128)]")
    for sl in (128, 256, 512):
        v3, vt = eval_v(m3, sl, nb=8, bs=8), eval_v(mt, sl, nb=8, bs=8)
        win = "Block-Sparse 3D WINS!" if v3 < vt else "Transformer leads"
        print(f"    seq_len={sl:3d} -> Block-Sparse 3D(v0.7): {v3:.4f} (PPL {math.exp(v3):5.2f}) | Transformer: {vt:.4f} (PPL {math.exp(vt):5.2f}) [{win}]")


if __name__ == "__main__":
    test_3d_exactness()
    test_pure_internal_mqar()
    test_dual_scope_3d_binding()
    test_shakespeare_3d()
    print("\n" + "=" * 78)
    print("ALL tt-1-Base v0.7 (BLOCK-SPARSE 3D) TECHNICAL VERIFICATIONS COMPLETED!")
    print("=" * 78)
