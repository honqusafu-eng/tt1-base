"""5-Minute GPU / AMD ROCm 7.2 MI300X Kernel Correctness & Roofline Speed Audit!

ALWAYS run this FIRST (on ModelScope free 36h NVIDIA 24G, then 5 min on MI300X 192G) before
launching a multi-hour pretraining run! Verifies:
  1. Hardware / ROCm / CUDA / Triton / Native BF16 detection
  2. Triton Fused SRAM Intra-Chunk Kernel (forward + ALL 4 backward grads) vs exact PyTorch reference
  3. Full Multi-Head Stable GDN-2 (Triton + Block Inverse + Token Packing) vs sequential reference
  4. Real GPU Throughput (tok/s) & Peak VRAM (GB) across:
       - v0.9 dense (unpacked, chunk-loop)
       - v1.0 packed + parallel block-inverse
       - v1.0 packed + Triton SRAM kernel
       - v1.0 packed + Triton + torch.compile
       - ModernTransformer (FlashAttention / AOTriton SDPA baseline)
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tt1_base import (
    TT1Config,
    TT1Model,
    chunkwise_stable_gdn2_scan,
    sequential_stable_gdn2_reference,
    triton_gdn2_intra_chunk_prep,
)
from tt1_base.baseline import ModernTransformer, TransformerConfig
from tt1_base.triton_gdn2 import HAS_TRITON, pytorch_gdn2_intra_chunk_prep_sweep


def detect_env():
    print("=" * 82)
    print("[1/4] HARDWARE & ROCm / CUDA ENVIRONMENT AUDIT")
    print("=" * 82)
    has_cuda = torch.cuda.is_available()
    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)
    dev_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if has_cuda else 0.0
    try:
        native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False)) if has_cuda else False
    except TypeError:
        native_bf16 = bool(torch.cuda.is_bf16_supported()) if has_cuda else False
    print(f"  Device      : {dev_name} ({vram_gb:.1f} GB VRAM)")
    print(f"  PyTorch     : {torch.__version__} | ROCm HIP={hip_ver} | CUDA={cuda_ver}")
    print(f"  Triton      : {HAS_TRITON} | Native BF16={native_bf16}")
    return torch.device("cuda" if has_cuda else "cpu"), (torch.bfloat16 if native_bf16 else torch.float16)


def verify_triton_kernel(device: torch.device):
    print("\n" + "=" * 82)
    print("[2/4] TRITON FUSED SRAM KERNEL EXACTNESS (FWD + ALL BWD GRADS + d=0.0)")
    print("=" * 82)
    torch.manual_seed(42)
    BN, C, D_K = 16, 16, 64
    q0 = torch.randn(BN, C, D_K, device=device)
    u0 = torch.randn(BN, C, D_K, device=device)
    r0 = torch.randn(BN, C, D_K, device=device)
    d0 = torch.rand(BN, C, D_K, device=device) * 2.0 - 1.0
    d0[:, 4, :8] = 0.0
    d0[:, 0, 8:16] = 0.0

    q1, u1, r1, d1 = [t.clone().requires_grad_(True) for t in (q0, u0, r0, d0)]
    outs1 = triton_gdn2_intra_chunk_prep(q1, u1, r1, d1)
    loss1 = sum((o ** 2).mean() for o in outs1)
    g1 = torch.autograd.grad(loss1, (q1, u1, r1, d1))

    q2, u2, r2, d2 = [t.clone().requires_grad_(True) for t in (q0, u0, r0, d0)]
    outs2 = pytorch_gdn2_intra_chunk_prep_sweep(q2, u2, r2, d2)
    loss2 = sum((o ** 2).mean() for o in outs2)
    g2 = torch.autograd.grad(loss2, (q2, u2, r2, d2))

    fwd_diff = max((a - b).abs().max().item() for a, b in zip(outs1, outs2))
    bwd_diff = max((a - b).abs().max().item() for a, b in zip(g1, g2))
    print(f"  Intra-chunk Triton vs Exact Ref | fwd max diff={fwd_diff:.2e} | bwd max diff={bwd_diff:.2e}")
    assert fwd_diff < 1e-4 and bwd_diff < 1e-4, f"Triton mismatch! fwd={fwd_diff}, bwd={bwd_diff}"

    # Full scan (parallel + Triton + block inverse) vs sequential reference
    B, T, d_k, d_v = 4, 37, 32, 32
    q = torch.nn.functional.normalize(torch.randn(B, T, d_k, device=device), dim=-1).requires_grad_(True)
    k = torch.nn.functional.normalize(torch.randn(B, T, d_k, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(B, T, d_v, device=device, requires_grad=True)
    d = (torch.rand(B, T, d_k, device=device) * 1.9 - 0.95).requires_grad_(True)
    b = (torch.rand(B, T, d_k, device=device) * 1.95).requires_grad_(True)
    w = torch.rand(B, T, d_v, device=device, requires_grad=True)
    S0 = (torch.randn(B, d_k, d_v, device=device) * 0.2).requires_grad_(True)
    sw = (torch.randn(d_k, device=device) * 0.3).requires_grad_(True)
    sb = torch.full((d_k,), -1.5, device=device, requires_grad=True)

    o_tri, S_tri = chunkwise_stable_gdn2_scan(q, k, v, d, b, w, S0=S0, chunk_size=16, sdg_weight=sw, sdg_bias=sb, parallel_chunk_prep=True, use_triton=True)
    g_tri = torch.autograd.grad((o_tri ** 2).mean() + 0.3 * (S_tri ** 2).mean(), [q, k, v, d, b, w, S0, sw, sb])

    t2 = [t.detach().clone().requires_grad_(True) for t in [q, k, v, d, b, w, S0, sw, sb]]
    o_seq, S_seq = sequential_stable_gdn2_reference(t2[0], t2[1], t2[2], t2[3], t2[4], t2[5], S0=t2[6], chunk_size=16, sdg_weight=t2[7], sdg_bias=t2[8])
    g_seq = torch.autograd.grad((o_seq ** 2).mean() + 0.3 * (S_seq ** 2).mean(), t2)

    s_fwd = max((o_tri - o_seq).abs().max().item(), (S_tri - S_seq).abs().max().item())
    s_bwd = max((a - b_).abs().max().item() for a, b_ in zip(g_tri, g_seq))
    print(f"  Full Scan (Triton+BlockInv)     | fwd max diff={s_fwd:.2e} | all-9-grad max diff={s_bwd:.2e}")
    assert s_fwd < 1e-4 and s_bwd < 1e-3
    print("  [PASS] Triton SRAM kernel & Block Inverse verified exact on device!")


def verify_token_packing_gpu(device: torch.device):
    print("\n" + "=" * 82)
    print("[3/4] MULTI-HEAD (H=4) + TRUE SPARSE TOKEN PACKING EQUIVALENCE")
    print("=" * 82)
    torch.manual_seed(7)
    cfg = TT1Config(
        vocab_size=256, d_model=128, state_mode="stable_gdn2_3d",
        n_state_regions=8, top_k_state=2, n_state_heads=4, delta_d_k=16, delta_d_v=16, delta_chunk_size=16,
        d_pinned=16, gate_rank=16, n_ffn_experts=8, top_k_ffn=2, d_ffn_shared=128, d_ffn_expert=64,
        n_core_layers=2, n_loops=1, max_loops=2, use_loop_gates=True, use_mtp=False,
        gdn2_use_sdg=False, pack_sparse_regions=False, use_parallel_chunk_prep=True, use_triton_gdn2=True,
    )
    m_dense = TT1Model(cfg).to(device)
    cfg_pack = TT1Config(**{**cfg.__dict__, "pack_sparse_regions": True})
    m_pack = TT1Model(cfg_pack).to(device)
    m_pack.load_state_dict(m_dense.state_dict())

    x = torch.randint(0, 256, (4, 64), device=device)
    y = torch.randint(0, 256, (4, 64), device=device)
    m_dense.eval(); m_pack.eval()
    l1, loss1 = m_dense(x, targets=y)
    l2, loss2 = m_pack(x, targets=y)
    loss1.backward(); loss2.backward()
    out_diff = (l1 - l2).abs().max().item()
    g_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_dense.parameters(), m_pack.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    print(f"  Multi-Head Packed vs Dense Mask | logit diff={out_diff:.2e} | max param grad diff={g_diff:.2e}")
    assert out_diff < 1e-4 and g_diff < 1e-3
    print("  [PASS] Multi-Head 3D Token Packing is mathematically identical to full masked scan!")


def bench_speed(device: torch.device, amp_dtype: torch.dtype):
    print("\n" + "=" * 82)
    print("[4/4] REAL GPU THROUGHPUT & PEAK VRAM ROOFLINE (v0.9 vs v1.0 Packed+Triton vs TF)")
    print("=" * 82)
    if device.type != "cuda":
        print("  [INFO] Running on CPU — skipping GPU roofline benchmark.")
        return

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    # Scale benchmark size automatically for 24GB NVIDIA vs 192GB MI300X!
    if vram_gb >= 100.0:
        B, T, D, n_core, H, M, E = 16, 2048, 1024, 6, 4, 16, 16
        tf_layers, tf_heads, tf_kv, tf_ffn = 12, 16, 4, 2816
        print(f"  [MI300X Profile] B={B}, T={T}, D={D}, H={H}x64x64, M={M} (K=2), E={E} (K=2), V=65536")
    else:
        B, T, D, n_core, H, M, E = 8, 1024, 512, 3, 2, 8, 8
        tf_layers, tf_heads, tf_kv, tf_ffn = 6, 8, 2, 1536
        print(f"  [24GB GPU Profile] B={B}, T={T}, D={D}, H={H}x64x64, M={M} (K=2), E={E} (K=2), V=50257")

    V = 65536 if vram_gb >= 100.0 else 50257
    x = torch.randint(0, V, (B, T), device=device)
    y = torch.randint(0, V, (B, T), device=device)

    def run_bench(label: str, model: torch.nn.Module, do_compile: bool = False):
        model = model.to(device).train()
        if do_compile:
            model = torch.compile(model)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        # Warmup (includes Triton / Inductor JIT compile!)
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x, targets=y, return_logits=False)
            loss.backward()
        torch.cuda.synchronize()

        n_iters = 8
        t0 = time.time()
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x, targets=y, return_logits=False)
            loss.backward()
        torch.cuda.synchronize()
        dt = time.time() - t0
        tps = (n_iters * B * T) / dt
        peak = torch.cuda.max_memory_allocated(device) / 1e9
        print(f"  {label:<36} | {tps:10,.0f} tok/s | Peak VRAM = {peak:5.2f} GB")
        del model
        torch.cuda.empty_cache()
        return tps

    base_kw = dict(
        vocab_size=V, d_model=D, state_mode="stable_gdn2_3d",
        n_state_regions=M, top_k_state=2, n_state_heads=H, delta_d_k=64, delta_d_v=64, delta_chunk_size=16,
        d_pinned=32, gate_rank=max(32, D // 16), n_ffn_experts=E, top_k_ffn=2,
        d_ffn_shared=D, d_ffn_expert=D, n_core_layers=n_core, n_loops=1, max_loops=3,
        use_loop_gates=True, use_mtp=True, fast_rank=8, use_fast_weights=True,
        grad_checkpointing=True, ce_chunk_size=1024,
    )

    t_v09 = run_bench("v0.9 Dense + ChunkLoop (baseline)", TT1Model(TT1Config(**{**base_kw, "pack_sparse_regions": False, "use_parallel_chunk_prep": False, "use_triton_gdn2": False})))
    t_v10p = run_bench("v1.0 Packed + Parallel BlockInv", TT1Model(TT1Config(**{**base_kw, "pack_sparse_regions": True, "use_parallel_chunk_prep": True, "use_triton_gdn2": False})))
    t_v10t = run_bench("v1.0 Packed + Triton SRAM", TT1Model(TT1Config(**{**base_kw, "pack_sparse_regions": True, "use_parallel_chunk_prep": True, "use_triton_gdn2": True})))
    try:
        t_v10c = run_bench("v1.0 Packed + Triton + compile", TT1Model(TT1Config(**{**base_kw, "pack_sparse_regions": True, "use_parallel_chunk_prep": True, "use_triton_gdn2": True})), do_compile=True)
    except Exception as e:
        print(f"  [WARN] torch.compile skipped ({e})")
        t_v10c = t_v10t

    tf_cfg = TransformerConfig(
        vocab_size=V, d_model=D, n_layers=tf_layers, n_heads=tf_heads, n_kv_heads=tf_kv,
        d_ffn=tf_ffn, max_seq_len=T * 2, use_qk_norm=True, grad_checkpointing=True, ce_chunk_size=1024,
    )
    t_tf = run_bench("ModernTransformer (Flash/AOTriton)", ModernTransformer(tf_cfg))
    print("-" * 82)
    print(f"  Speedup vs old v0.9 : {t_v10t / max(t_v09, 1):.2f}x (eager Triton) | {t_v10c / max(t_v09, 1):.2f}x (compiled)")
    print(f"  Ratio vs Transformer: {t_v10t / max(t_tf, 1):.2f}x (eager Triton) | {t_v10c / max(t_tf, 1):.2f}x (compiled)")


if __name__ == "__main__":
    dev, dtype = detect_env()
    verify_triton_kernel(dev)
    verify_token_packing_gpu(dev)
    bench_speed(dev, dtype)
    print("\nALL GPU / ROCm AUDIT CHECKS PASSED!")
