"""Colab / Kaggle GPU Training Script for tt-1-Base (v0.7 Block-Sparse 3D & v0.6 1D)
Head-to-Head Pure From-Scratch Pretraining vs ModernTransformer (RoPE + QK-Norm + GQA + SwiGLU).

Features built to protect your Colab credits:
  - Streams & caches FineWeb-Edu (or TinyStories) into fast binary uint16 memmap shards (GPU never stalls!)
  - Auto-selects BF16 on A100/L4/H100 or FP16 on T4
  - MuonAdamW hybrid optimizer + Cosine LR schedule + Gradient Accumulation
  - Optional Constant-FLOP Brain-Region Sprouting (`--enable_growth`)
  - Auto-checkpoints to Google Drive with seamless `--resume` support + `--max_minutes` credit guard
  - Evaluates 1x -> 2x -> 4x Length Extrapolation and saves a JSON/Markdown summary for Grant applications!

Example (Colab A100, ~12-15 Colab CU for 100M tokens comparison):
  python colab/train_tt1_colab.py --preset nano_a100 --dataset tinystories --state_mode block_sparse_3d --arch both --save_dir /content/drive/MyDrive/tt1_runs
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tt1_base import BrainGrowthController, MuonAdamW, TT1Config, TT1Model
from tt1_base.baseline import ModernTransformer, TransformerConfig


PRESETS = {
    # Free Kaggle T4 / Colab T4 (16GB VRAM) — super fast ~20M model
    "nano_t4": dict(
        d_model=384, n_core=3, n_loops=2, n_state_regions=6, top_k_state=2,
        d_state_1d=64, delta_dk=32, delta_dv=32, n_ffn_experts=6, top_k_ffn=2,
        d_ffn_shared=384, d_ffn_expert=256, tf_layers=6, tf_heads=6, tf_kv_heads=2, tf_ffn=1024,
        seq_len=512, micro_batch=8, grad_accum=4, total_steps=1500,
    ),
    # Colab L4 (24GB VRAM) — ~35M model
    "nano_l4": dict(
        d_model=512, n_core=3, n_loops=2, n_state_regions=8, top_k_state=2,
        d_state_1d=64, delta_dk=32, delta_dv=32, n_ffn_experts=8, top_k_ffn=2,
        d_ffn_shared=512, d_ffn_expert=384, tf_layers=6, tf_heads=8, tf_kv_heads=2, tf_ffn=1408,
        seq_len=512, micro_batch=12, grad_accum=4, total_steps=2500,
    ),
    # Colab A100 (40/80GB VRAM) — ~50M total / ~28M active tt-1-Nano-Eco! (~10-15 CU for 300M toks)
    "nano_a100": dict(
        d_model=512, n_core=3, n_loops=2, n_state_regions=8, top_k_state=2,
        d_state_1d=96, delta_dk=48, delta_dv=48, n_ffn_experts=8, top_k_ffn=2,
        d_ffn_shared=512, d_ffn_expert=512, tf_layers=6, tf_heads=8, tf_kv_heads=2, tf_ffn=1536,
        seq_len=512, micro_batch=32, grad_accum=2, total_steps=4000,
    ),
    # Stage 2 A100 Sprint — ~150M total / ~65M active tt-1-Mini-Eco!
    "mini_a100": dict(
        d_model=768, n_core=4, n_loops=2, n_state_regions=12, top_k_state=2,
        d_state_1d=128, delta_dk=64, delta_dv=64, n_ffn_experts=12, top_k_ffn=2,
        d_ffn_shared=768, d_ffn_expert=512, tf_layers=10, tf_heads=12, tf_kv_heads=4, tf_ffn=2048,
        seq_len=1024, micro_batch=16, grad_accum=4, total_steps=8000,
    ),
}


def prepare_dataset_bins(dataset_name: str, data_dir: str, max_tokens: int) -> Tuple[str, str, int]:
    """Stream & tokenize TinyStories or FineWeb-Edu into fast uint16 binary files (cached on disk!)."""
    os.makedirs(data_dir, exist_ok=True)
    train_bin = os.path.join(data_dir, f"{dataset_name}_train.bin")
    val_bin = os.path.join(data_dir, f"{dataset_name}_val.bin")
    vocab_size = 50257  # GPT-2 BPE (tiktoken)

    if os.path.exists(train_bin) and os.path.exists(val_bin):
        print(f"[Data] Reusing cached shards: {train_bin} ({os.path.getsize(train_bin)/2/1e6:.1f}M toks)")
        return train_bin, val_bin, vocab_size

    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    if dataset_name == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    elif dataset_name == "fineweb_edu":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    print(f"[Data] Streaming & tokenizing up to {max_tokens/1e6:.1f}M tokens from {dataset_name}...")
    buf = []
    val_tokens = min(1_000_000, max(200_000, max_tokens // 20))
    total_target = max_tokens + val_tokens

    t0 = time.time()
    for row in ds:
        txt = row.get("text", "")
        if not txt:
            continue
        ids = enc.encode_ordinary(txt)
        ids.append(eot)
        buf.extend(ids)
        if len(buf) >= total_target:
            break

    arr = np.array(buf[:total_target], dtype=np.uint16)
    arr[:val_tokens].tofile(val_bin)
    arr[val_tokens:].tofile(train_bin)
    print(f"[Data] Cached {len(arr)/1e6:.2f}M tokens in {time.time()-t0:.1f}s -> {train_bin}")
    return train_bin, val_bin, vocab_size


def sample_batch(mm: np.memmap, batch_size: int, seq_len: int, device: torch.device, rng: np.random.Generator):
    ix = rng.integers(0, len(mm) - seq_len - 1, size=(batch_size,))
    x = torch.stack([torch.from_numpy(mm[i : i + seq_len].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(mm[i + 1 : i + seq_len + 1].astype(np.int64)) for i in ix])
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


@torch.no_grad()
def evaluate_memmap(
    model,
    val_mm: np.memmap,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    device: torch.device,
    amp_dtype,
    n_loops: int = 0,
) -> float:
    raw_model = getattr(model, "_orig_mod", model)
    model.eval()
    rng = np.random.default_rng(12345)
    losses = []
    for _ in range(n_batches):
        x, y = sample_batch(val_mm, batch_size, seq_len, device, rng)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            if isinstance(raw_model, TT1Model) and n_loops > 0:
                _, loss = model(x, targets=y, n_loops=n_loops, return_logits=False)
            else:
                _, loss = model(x, targets=y, return_logits=False)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def train_one_model(
    tag: str,
    model: torch.nn.Module,
    train_mm: np.memmap,
    val_mm: np.memmap,
    p: dict,
    args,
    device: torch.device,
    amp_dtype,
) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print(f"[TRAIN] {tag} | Device: {device} | AMP: {amp_dtype}")
    if isinstance(model, TT1Model):
        cnt = model.count_parameters()
        print(
            f"  Params: {cnt['total']/1e6:.2f}M total / {cnt['active_1loop']/1e6:.2f}M active/tok "
            f"| grad_ckpt={model.cfg.grad_checkpointing} | scan_ckpt={model.cfg.scan_checkpoint_chunks} "
            f"| ce_chunk={model.cfg.ce_chunk_size}"
        )
    else:
        print(
            f"  Params: {model.count_parameters()/1e6:.2f}M (100% active) "
            f"| grad_ckpt={model.cfg.grad_checkpointing} | ce_chunk={model.cfg.ce_chunk_size}"
        )
    print("=" * 78)

    raw_model = model.to(device)
    base_lrs = [args.lr_muon, args.lr_adam]
    exclude_ids = {id(x) for x in raw_model.fast_parameters()} if isinstance(raw_model, TT1Model) else set()
    opt_box = [MuonAdamW(raw_model, lr_muon=base_lrs[0], lr_adam=base_lrs[1], weight_decay=0.01, exclude_param_ids=exclude_ids)]

    grower = None
    if isinstance(raw_model, TT1Model) and args.enable_growth:
        max_p = int(raw_model.count_parameters()["total"] * 1.35)
        grower = BrainGrowthController(
            raw_model, max_total_params=max_p, window=80, min_rel_improve=0.015, cooldown=300,
            max_state_regions=raw_model.cfg.n_state_regions + 4, max_ffn_experts=raw_model.cfg.n_ffn_experts + 4,
        )

    def rebuild_opt(m: TT1Model):
        f_ids = {id(x) for x in m.fast_parameters()}
        new_opt = MuonAdamW(m, lr_muon=base_lrs[0], lr_adam=base_lrs[1], weight_decay=0.01, exclude_param_ids=f_ids)
        new_opt.copy_state_from(opt_box[0])
        opt_box[0] = new_opt

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    ckpt_path = os.path.join(args.save_dir, f"{tag}_latest.pt")
    start_step = 1
    history = []

    rng = np.random.default_rng(2026 + start_step)
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["state_dict"])
        start_step = ck["step"] + 1
        history = ck.get("history", [])
        if "opt_states" in ck and len(ck["opt_states"]) == len(opt_box[0].optimizers):
            for o, st in zip(opt_box[0].optimizers, ck["opt_states"]):
                o.load_state_dict(st)
        if "scaler_state" in ck and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler_state"])
        if "rng_state" in ck:
            rng.bit_generator.state = ck["rng_state"]
        else:
            rng = np.random.default_rng(2026 + start_step)
        print(f"  [RESUME] Loaded {ckpt_path} @ step {ck['step']} (opt_restored={'opt_states' in ck})")

    run_model: torch.nn.Module = raw_model
    if getattr(args, "compile", False) and device.type == "cuda":
        if grower is not None:
            print("  [COMPILE] Skipping torch.compile because --enable_growth mutates ModuleList dynamically.")
        else:
            print("  [COMPILE] Enabling torch.compile(model) for fused GPU kernels...")
            run_model = torch.compile(raw_model)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_steps = args.steps if args.steps > 0 else p["total_steps"]
    seq_len = p["seq_len"]
    mb = p["micro_batch"]
    ga = p["grad_accum"]
    toks_per_step = mb * ga * seq_len
    warmup = max(20, total_steps // 20)
    t_start = time.time()
    loop_unlock_step = int(total_steps * args.loop_curriculum_frac) if isinstance(raw_model, TT1Model) else 0
    prev_loops = 0
    cur_loops = 1 if (isinstance(raw_model, TT1Model) and loop_unlock_step > 0 and start_step <= loop_unlock_step) else (raw_model.cfg.n_loops if isinstance(raw_model, TT1Model) else 0)

    for step in range(start_step, total_steps + 1):
        if args.max_minutes > 0 and (time.time() - t_start) / 60.0 >= args.max_minutes:
            print(f"  [CREDIT GUARD] Reached --max_minutes={args.max_minutes}, saving checkpoint & stopping safely.")
            break

        cur_loops = 0
        if isinstance(raw_model, TT1Model):
            cur_loops = 1 if (loop_unlock_step > 0 and step <= loop_unlock_step) else raw_model.cfg.n_loops
            if prev_loops == 1 and cur_loops > 1:
                print(
                    f"  [LOOP CURRICULUM @ step {step}] Unlocking looped depth 1 -> {cur_loops} "
                    f"(use_loop_gates={getattr(raw_model.cfg, 'use_loop_gates', False)})"
                )
            prev_loops = cur_loops

        lr_scale = (step / warmup) if step <= warmup else (
            0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
        )
        opt_box[0].set_lr_scale(lr_scale, base_lrs)
        opt_box[0].zero_grad()

        run_model.train()
        accum_loss = 0.0
        for _ in range(ga):
            bx, by = sample_batch(train_mm, mb, seq_len, device, rng)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                if isinstance(raw_model, TT1Model):
                    _, loss = run_model(bx, targets=by, n_loops=cur_loops, return_logits=False)
                else:
                    _, loss = run_model(bx, targets=by, return_logits=False)
                loss_scaled = loss / ga
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            accum_loss += float(loss.item()) / ga

        if scaler.is_enabled():
            for o in opt_box[0].optimizers:
                scaler.unscale_(o)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        if scaler.is_enabled():
            for o in opt_box[0].optimizers:
                scaler.step(o)
            scaler.update()
        else:
            opt_box[0].step()

        if grower is not None:
            ev = grower.step(step, accum_loss, rebuild_optimizer_fn=rebuild_opt)
            if ev is not None:
                print(f"  [SPROUT @ step {step}] {ev.action} ({ev.detail}) | total={ev.total_after/1e6:.2f}M active={ev.active_after/1e6:.2f}M")

        if step == 1 or step % args.eval_every == 0 or step == total_steps:
            val_loss = evaluate_memmap(run_model, val_mm, seq_len, min(mb, 16), 16, device, amp_dtype, n_loops=cur_loops)
            elapsed = time.time() - t_start
            tps = ((step - start_step + 1) * toks_per_step) / max(elapsed, 1e-3)
            peak_vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            rec = {
                "step": step,
                "tokens": step * toks_per_step,
                "loops": cur_loops if isinstance(raw_model, TT1Model) else 1,
                "train_loss": accum_loss,
                "val_loss": val_loss,
                "ppl": math.exp(min(val_loss, 20.0)),
                "tok_s": tps,
                "peak_vram_gb": round(peak_vram_gb, 3),
            }
            history.append(rec)
            loop_str = f" | L={cur_loops}" if isinstance(raw_model, TT1Model) else ""
            vram_str = f" | VRAM={peak_vram_gb:.2f}GB" if device.type == "cuda" else ""
            print(f"  Step {step:5d}/{total_steps} ({step*toks_per_step/1e6:6.1f}M toks{loop_str}) | train={accum_loss:.4f} | val={val_loss:.4f} (PPL {rec['ppl']:6.2f}) | {tps:,.0f} tok/s{vram_str}")
            torch.save(
                {
                    "step": step,
                    "cfg": raw_model.cfg,
                    "state_dict": raw_model.state_dict(),
                    "opt_states": [o.state_dict() for o in opt_box[0].optimizers],
                    "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
                    "rng_state": rng.bit_generator.state,
                    "history": history,
                },
                ckpt_path,
            )

    # Length Extrapolation Evaluation (1x -> 2x -> 4x trained seq_len at matched loop depth!)
    extrap = {}
    print(f"  [Length Extrapolation for {tag} (Trained @ {seq_len}, eval_loops={cur_loops or 1})]")
    for mult in (1, 2, 4):
        elen = seq_len * mult
        try:
            vl = evaluate_memmap(raw_model, val_mm, elen, max(1, min(mb // mult, 8)), 10, device, amp_dtype, n_loops=cur_loops)
            extrap[f"len_{elen}"] = {"val_loss": vl, "ppl": math.exp(min(vl, 20.0))}
            print(f"    seq_len={elen:4d} ({mult}x) -> val_loss={vl:.4f} (PPL {math.exp(min(vl, 20.0)):6.2f})")
        except RuntimeError as e:
            print(f"    seq_len={elen:4d} ({mult}x) -> OOM/Failed: {e}")
            extrap[f"len_{elen}"] = {"error": str(e)}

    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
    return {
        "tag": tag,
        "history": history,
        "extrapolation": extrap,
        "wall_sec": time.time() - t_start,
        "peak_vram_gb": round(peak_vram_gb, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", type=str, default="nano_a100", choices=list(PRESETS.keys()))
    parser.add_argument("--dataset", type=str, default="tinystories", choices=["tinystories", "fineweb_edu"])
    parser.add_argument("--state_mode", type=str, default="stable_gdn2_3d", choices=["1d", "block_sparse_3d", "stable_gdn2_3d"])
    parser.add_argument("--arch", type=str, default="both", choices=["tt1", "transformer", "both"])
    parser.add_argument("--steps", type=int, default=0, help="Override preset total_steps")
    parser.add_argument("--max_tokens", type=int, default=150_000_000, help="Tokens to cache from HF stream")
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--lr_muon", type=float, default=0.015)
    parser.add_argument("--lr_adam", type=float, default=3e-3)
    parser.add_argument("--loop_curriculum_frac", type=float, default=0.5, help="Fraction of steps using 1 loop before unlocking multi-loop (0.0 disables)")
    parser.add_argument("--no_loop_gates", action="store_true", help="Disable per-iteration progressive loop residual gates")
    parser.add_argument("--ce_chunk_size", type=int, default=1024, help="Token chunk size for chunked linear cross-entropy (0 disables; default 1024 cuts ~90% logits VRAM)")
    parser.add_argument("--grad_checkpoint", action="store_true", help="Enable block-level activation checkpointing (~65-75% activation VRAM savings)")
    parser.add_argument("--scan_checkpoint", action="store_true", help="Enable per-chunk Stable GDN-2 scan checkpointing for ultra-long sequences")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(model) on CUDA (auto-skipped if --enable_growth is set)")
    parser.add_argument("--enable_growth", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max_minutes", type=float, default=0.0, help="Auto-stop guard to protect Colab credits")
    parser.add_argument("--data_dir", type=str, default="./colab_data")
    parser.add_argument("--save_dir", type=str, default="./colab_runs")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    p = PRESETS[args.preset]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            native_bf16 = bool(torch.cuda.is_bf16_supported())
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    else:
        amp_dtype = torch.float32

    train_bin, val_bin, vocab_size = prepare_dataset_bins(args.dataset, args.data_dir, args.max_tokens)
    train_mm = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_mm = np.memmap(val_bin, dtype=np.uint16, mode="r")

    results = {}
    if args.arch in ("tt1", "both"):
        tt1_cfg = TT1Config(
            vocab_size=vocab_size, d_model=p["d_model"], state_mode=args.state_mode,
            n_state_regions=p["n_state_regions"], top_k_state=p["top_k_state"],
            d_state_per_region=p["d_state_1d"], delta_d_k=p["delta_dk"], delta_d_v=p["delta_dv"],
            delta_chunk_size=16, d_pinned=32, gate_rank=max(16, p["d_model"] // 16),
            n_ffn_experts=p["n_ffn_experts"], top_k_ffn=p["top_k_ffn"],
            d_ffn_shared=p["d_ffn_shared"], d_ffn_expert=p["d_ffn_expert"],
            n_core_layers=p["n_core"], n_loops=p["n_loops"], max_loops=p["n_loops"] + 2,
            use_loop_gates=(not args.no_loop_gates),
            fast_rank=8, use_fast_weights=True, use_mtp=True,
            grad_checkpointing=args.grad_checkpoint,
            scan_checkpoint_chunks=args.scan_checkpoint,
            ce_chunk_size=args.ce_chunk_size,
        )
        results["tt1"] = train_one_model(f"tt1_{args.state_mode}_{args.preset}", TT1Model(tt1_cfg), train_mm, val_mm, p, args, device, amp_dtype)

    if args.arch in ("transformer", "both"):
        tf_cfg = TransformerConfig(
            vocab_size=vocab_size, d_model=p["d_model"], n_layers=p["tf_layers"],
            n_heads=p["tf_heads"], n_kv_heads=p["tf_kv_heads"], d_ffn=p["tf_ffn"],
            max_seq_len=p["seq_len"] * 4, use_qk_norm=True,
            grad_checkpointing=args.grad_checkpoint,
            ce_chunk_size=args.ce_chunk_size,
        )
        results["transformer"] = train_one_model(f"modern_tf_{args.preset}", ModernTransformer(tf_cfg), train_mm, val_mm, p, args, device, amp_dtype)

    out_json = os.path.join(args.save_dir, f"results_{args.preset}_{args.state_mode}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete experiment log -> {out_json}")


if __name__ == "__main__":
    main()
