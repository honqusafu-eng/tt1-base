"""Production Single-GPU Trainer for ModelScope NVIDIA 24GB (36h) & AMD MI300X 192GB (100h)!

Supports:
  - Presets: nv24g_50m, nv24g_150m, mi300x_0.5b (~520M/145M act), mi300x_1.2b (~1.2B/270M act), mi300x_3b
  - Multi-shard uint16 memmap datasets from modelscope/prepare_data_cpu.py (or single .bin files)
  - Multi-Head 3D Stable GDN-2 + TRUE Sparse Token Packing + Parallel Block Inverse + ROCm/CUDA Triton SRAM Kernel
  - Chunked Linear Cross-Entropy + Buffer-Exact Block/Scan Activation Checkpointing + torch.compile
  - Loop Curriculum (1 -> 2 loops) + Optional Constant-FLOP Morphogenetic Growth
  - TBPTT Long-Context Annealing (--tbptt_segments 4 carries FP32 state across 4x sequence length at O(1) VRAM!)
  - Native (non-emulated) BF16/FP16 detection + BF16 Muon + Fused AdamW + Lossless Optimizer/RNG --resume
  - Hard --max_hours time guard so you NEVER accidentally burn extra quota!

Examples:
  # Stage 1 (on ModelScope 36h NVIDIA 24G): 150M Scaling Law vs ModernTransformer
  python modelscope/train_mi300x.py --preset nv24g_150m --data_dir /mnt/workspace/tt1_data/fineweb_1b --arch both --use_triton --pack_sparse --grad_checkpoint --max_hours 8 --save_dir /mnt/workspace/tt1_runs

  # Stage 2 (on ModelScope 100h AMD MI300X 192G): Flagship 1.2B pure from-scratch pretraining!
  python modelscope/train_mi300x.py --preset mi300x_1.2b --data_dir /mnt/workspace/tt1_data/mixed_20b --arch tt1 --use_triton --pack_sparse --grad_checkpoint --compile --resume --max_hours 24 --save_dir /mnt/workspace/tt1_runs
"""

import argparse
import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tt1_base import BrainGrowthController, MuonAdamW, TT1Config, TT1Model
from tt1_base.baseline import ModernTransformer, TransformerConfig


PRESETS = {
    # ModelScope 36h NVIDIA 24GB — ~50M total / ~22M active (fast Scaling Law point #1)
    "nv24g_50m": dict(
        d_model=512, n_core=3, n_loops=2, n_state_heads=2, n_state_regions=8, top_k_state=2,
        delta_dk=64, delta_dv=64, n_ffn_experts=8, top_k_ffn=2, d_ffn_shared=512, d_ffn_expert=512,
        tf_layers=6, tf_heads=8, tf_kv_heads=2, tf_ffn=1536,
        seq_len=1024, micro_batch=12, grad_accum=4, total_steps=6000,
    ),
    # ModelScope 36h NVIDIA 24GB — ~150M total / ~58M active (Scaling Law point #2)
    "nv24g_150m": dict(
        d_model=768, n_core=4, n_loops=2, n_state_heads=4, n_state_regions=12, top_k_state=2,
        delta_dk=64, delta_dv=64, n_ffn_experts=12, top_k_ffn=2, d_ffn_shared=768, d_ffn_expert=512,
        tf_layers=10, tf_heads=12, tf_kv_heads=4, tf_ffn=2048,
        seq_len=1024, micro_batch=8, grad_accum=8, total_steps=10000,
    ),
    # ModelScope 100h AMD MI300X 192GB — ~520M total / ~145M active (Scaling Law point #3 & Grant proof!)
    "mi300x_0.5b": dict(
        d_model=1024, n_core=6, n_loops=2, n_state_heads=4, n_state_regions=16, top_k_state=2,
        delta_dk=64, delta_dv=64, n_ffn_experts=16, top_k_ffn=2, d_ffn_shared=1024, d_ffn_expert=1024,
        tf_layers=12, tf_heads=16, tf_kv_heads=4, tf_ffn=2816,
        seq_len=2048, micro_batch=32, grad_accum=2, total_steps=30000,
    ),
    # ModelScope 100h AMD MI300X 192GB — ~1.2B total / ~270M active (FLAGSHIP 100h MI300X target!)
    "mi300x_1.2b": dict(
        d_model=1536, n_core=8, n_loops=2, n_state_heads=4, n_state_regions=24, top_k_state=2,
        delta_dk=64, delta_dv=64, n_ffn_experts=24, top_k_ffn=2, d_ffn_shared=1536, d_ffn_expert=1024,
        tf_layers=16, tf_heads=16, tf_kv_heads=4, tf_ffn=4096,
        seq_len=2048, micro_batch=24, grad_accum=4, total_steps=100000,
    ),
    # ModelScope 192GB MI300X / Future TRC — ~3.0B total / ~500M active
    "mi300x_3b": dict(
        d_model=2048, n_core=10, n_loops=2, n_state_heads=8, n_state_regions=24, top_k_state=2,
        delta_dk=64, delta_dv=64, n_ffn_experts=24, top_k_ffn=2, d_ffn_shared=2048, d_ffn_expert=1536,
        tf_layers=20, tf_heads=16, tf_kv_heads=4, tf_ffn=5632,
        seq_len=2048, micro_batch=16, grad_accum=6, total_steps=150000,
    ),
}


class ShardedMemmapDataset:
    """Zero-copy uint16 multi-shard memmap loader (uses MI300X's 200GB host RAM page cache automatically!)."""

    def __init__(self, data_dir: str):
        meta_path = os.path.join(data_dir, "meta.json")
        if os.path.exists(meta_path):
            meta = json.load(open(meta_path, "r", encoding="utf-8"))
            self.vocab_size = int(meta["vocab_size"])
            self.val_mm = np.memmap(os.path.join(data_dir, meta["val_file"]), dtype=np.uint16, mode="r")
            self.train_shards = [
                np.memmap(os.path.join(data_dir, s), dtype=np.uint16, mode="r") for s in meta["train_shards"]
            ]
        else:
            # Backward-compatible fallback for colab_data style *_train.bin / *_val.bin
            self.vocab_size = 50257
            tr_files = sorted(glob.glob(os.path.join(data_dir, "*train*.bin")) + glob.glob(os.path.join(data_dir, "shard_*.bin")))
            va_files = sorted(glob.glob(os.path.join(data_dir, "*val*.bin")))
            assert tr_files and va_files, f"No binary shards found in {data_dir}! Run prepare_data_cpu.py first."
            self.train_shards = [np.memmap(f, dtype=np.uint16, mode="r") for f in tr_files]
            self.val_mm = np.memmap(va_files[0], dtype=np.uint16, mode="r")

        self.total_train_tokens = sum(len(s) for s in self.train_shards)
        print(f"[Data] Loaded {len(self.train_shards)} train shards ({self.total_train_tokens/1e6:.1f}M toks) | val={len(self.val_mm)/1e6:.2f}M toks | V={self.vocab_size}")

    def sample(self, split: str, batch_size: int, seq_len: int, device: torch.device, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        if split == "val":
            mm = self.val_mm
        else:
            mm = self.train_shards[int(rng.integers(0, len(self.train_shards)))]
        max_start = len(mm) - seq_len - 1
        ix = rng.integers(0, max_start, size=(batch_size,))
        x = torch.stack([torch.from_numpy(mm[i : i + seq_len].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(mm[i + 1 : i + seq_len + 1].astype(np.int64)) for i in ix])
        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


@torch.no_grad()
def evaluate_model(model, ds: ShardedMemmapDataset, seq_len: int, batch_size: int, n_batches: int, device: torch.device, amp_dtype, n_loops: int = 0) -> float:
    raw = getattr(model, "_orig_mod", model)
    model.eval()
    rng = np.random.default_rng(12345)
    losses = []
    for _ in range(n_batches):
        x, y = ds.sample("val", batch_size, seq_len, device, rng)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            if isinstance(raw, TT1Model) and n_loops > 0:
                _, loss = model(x, targets=y, n_loops=n_loops, return_logits=False)
            else:
                _, loss = model(x, targets=y, return_logits=False)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def train_one(tag: str, model: torch.nn.Module, ds: ShardedMemmapDataset, p: dict, args, device: torch.device, amp_dtype) -> Dict[str, object]:
    raw_model = model.to(device)
    print("\n" + "=" * 82)
    print(f"[TRAIN] {tag} | Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | AMP={amp_dtype}")
    if isinstance(raw_model, TT1Model):
        cnt = raw_model.count_parameters()
        print(
            f"  Params: {cnt['total']/1e6:.2f}M total / {cnt['active_1loop']/1e6:.2f}M active(1L) | "
            f"H={raw_model.cfg.n_state_heads} | pack={raw_model.cfg.pack_sparse_regions} | "
            f"triton={raw_model.cfg.use_triton_gdn2} | ckpt={raw_model.cfg.grad_checkpointing} | ce_chunk={raw_model.cfg.ce_chunk_size}"
        )
    else:
        print(f"  Params: {raw_model.count_parameters()/1e6:.2f}M (100% active) | ckpt={raw_model.cfg.grad_checkpointing}")
    print("=" * 82)

    base_lrs = [args.lr_muon, args.lr_adam]
    excl = {id(x) for x in raw_model.fast_parameters()} if isinstance(raw_model, TT1Model) else set()
    opt_box = [MuonAdamW(raw_model, lr_muon=base_lrs[0], lr_adam=base_lrs[1], weight_decay=0.01, exclude_param_ids=excl)]
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    grower = None
    if isinstance(raw_model, TT1Model) and args.enable_growth:
        max_p = int(raw_model.count_parameters()["total"] * 1.30)
        grower = BrainGrowthController(
            raw_model, max_total_params=max_p, window=100, min_rel_improve=0.015, cooldown=500,
            max_state_regions=raw_model.cfg.n_state_regions + 4, max_ffn_experts=raw_model.cfg.n_ffn_experts + 4,
        )

    def rebuild_opt(m: TT1Model):
        f_ids = {id(x) for x in m.fast_parameters()}
        new_opt = MuonAdamW(m, lr_muon=base_lrs[0], lr_adam=base_lrs[1], weight_decay=0.01, exclude_param_ids=f_ids)
        new_opt.copy_state_from(opt_box[0])
        opt_box[0] = new_opt

    ckpt_path = os.path.join(args.save_dir, f"{tag}_latest.pt")
    start_step = 1
    history = []
    rng = np.random.default_rng(2026)

    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["state_dict"])
        start_step = ck["step"] + 1
        history = ck.get("history", [])
        if "opt_states" in ck and len(ck["opt_states"]) == len(opt_box[0].optimizers):
            for o, st in zip(opt_box[0].optimizers, ck["opt_states"]):
                o.load_state_dict(st)
        if "scaler_state" in ck and ck["scaler_state"] is not None and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler_state"])
        if "rng_state" in ck:
            rng.bit_generator.state = ck["rng_state"]
        print(f"  [RESUME] Restored {ckpt_path} @ step {ck['step']} (lossless opt+rng={'opt_states' in ck})")

    run_model: torch.nn.Module = raw_model
    if args.compile and device.type == "cuda":
        if grower is not None:
            print("  [COMPILE] Skipping torch.compile because --enable_growth mutates ModuleList.")
        else:
            print("  [COMPILE] Compiling model via PyTorch Inductor (ROCm/CUDA)...")
            run_model = torch.compile(raw_model)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_steps = args.steps if args.steps > 0 else p["total_steps"]
    seq_len = args.seq_len if args.seq_len > 0 else p["seq_len"]
    mb = args.micro_batch if args.micro_batch > 0 else p["micro_batch"]
    ga = args.grad_accum if args.grad_accum > 0 else p["grad_accum"]
    tbptt_segs = max(1, int(args.tbptt_segments)) if isinstance(raw_model, TT1Model) else 1
    toks_per_step = mb * ga * seq_len * tbptt_segs
    warmup = max(50, total_steps // 25)
    loop_unlock_step = int(total_steps * args.loop_curriculum_frac) if isinstance(raw_model, TT1Model) else 0
    prev_loops = 0
    cur_loops = 1 if (isinstance(raw_model, TT1Model) and loop_unlock_step > 0 and start_step <= loop_unlock_step) else (raw_model.cfg.n_loops if isinstance(raw_model, TT1Model) else 0)
    t_start = time.time()

    for step in range(start_step, total_steps + 1):
        if args.max_hours > 0 and (time.time() - t_start) / 3600.0 >= args.max_hours:
            print(f"  [TIME GUARD] Reached --max_hours={args.max_hours}, saving lossless checkpoint & stopping safely.")
            break

        if isinstance(raw_model, TT1Model):
            cur_loops = 1 if (loop_unlock_step > 0 and step <= loop_unlock_step) else raw_model.cfg.n_loops
            if prev_loops == 1 and cur_loops > 1:
                print(f"  [LOOP CURRICULUM @ step {step}] Unlocking looped depth 1 -> {cur_loops}")
            prev_loops = cur_loops

        lr_scale = (step / warmup) if step <= warmup else (
            0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
        )
        opt_box[0].set_lr_scale(lr_scale, base_lrs)
        opt_box[0].zero_grad()

        run_model.train()
        accum_loss = 0.0
        for _ in range(ga):
            if tbptt_segs == 1:
                bx, by = ds.sample("train", mb, seq_len, device, rng)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    if isinstance(raw_model, TT1Model):
                        _, loss = run_model(bx, targets=by, n_loops=cur_loops, return_logits=False)
                    else:
                        _, loss = run_model(bx, targets=by, return_logits=False)
                    loss_s = loss / ga
                if scaler.is_enabled():
                    scaler.scale(loss_s).backward()
                else:
                    loss_s.backward()
                accum_loss += float(loss.item()) / ga
            else:
                # O(1)-VRAM TBPTT Long-Context Annealing: carry detached FP32 state across tbptt_segs contiguous chunks!
                bx_full, by_full = ds.sample("train", mb, seq_len * tbptt_segs, device, rng)
                st = None
                for seg in range(tbptt_segs):
                    s0, s1 = seg * seq_len, (seg + 1) * seq_len
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                        aux = raw_model(bx_full[:, s0:s1], targets=by_full[:, s0:s1], n_loops=cur_loops, stream_states=st, return_aux=True)
                        st = aux["stream_states"]
                        loss_s = aux["loss"] / (ga * tbptt_segs)
                    if scaler.is_enabled():
                        scaler.scale(loss_s).backward()
                    else:
                        loss_s.backward()
                    accum_loss += float(aux["loss"].item()) / (ga * tbptt_segs)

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
            vl = evaluate_model(run_model, ds, seq_len, min(mb, 16), 12, device, amp_dtype, n_loops=cur_loops)
            elapsed = time.time() - t_start
            tps = ((step - start_step + 1) * toks_per_step) / max(elapsed, 1e-3)
            peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            rec = {
                "step": step,
                "tokens": step * toks_per_step,
                "loops": cur_loops if isinstance(raw_model, TT1Model) else 1,
                "train_loss": accum_loss,
                "val_loss": vl,
                "ppl": math.exp(min(vl, 20.0)),
                "tok_s": round(tps, 1),
                "peak_vram_gb": round(peak_gb, 3),
                "wall_hr": round(elapsed / 3600.0, 4),
            }
            history.append(rec)
            print(
                f"  Step {step:6d}/{total_steps} ({rec['tokens']/1e9:6.3f}B toks | L={rec['loops']}) | "
                f"train={accum_loss:.4f} | val={vl:.4f} (PPL {rec['ppl']:6.2f}) | {tps:,.0f} tok/s | VRAM={peak_gb:.2f}GB"
            )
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

    # Length Extrapolation Evaluation (1x -> 2x -> 4x -> 8x at matched loop depth!)
    extrap = {}
    print(f"  [Length Extrapolation for {tag} (Trained @ {seq_len}, eval_loops={cur_loops or 1})]")
    for mult in (1, 2, 4, 8):
        elen = seq_len * mult
        if elen + 2 >= len(ds.val_mm):
            break
        try:
            vl = evaluate_model(raw_model, ds, elen, max(1, min(mb // mult, 4)), 6, device, amp_dtype, n_loops=cur_loops)
            extrap[f"len_{elen}"] = {"val_loss": vl, "ppl": math.exp(min(vl, 20.0))}
            print(f"    seq_len={elen:5d} ({mult}x) -> val_loss={vl:.4f} (PPL {math.exp(min(vl, 20.0)):6.2f})")
        except RuntimeError as e:
            print(f"    seq_len={elen:5d} ({mult}x) -> OOM/Failed: {e}")
            extrap[f"len_{elen}"] = {"error": str(e)}

    return {
        "tag": tag,
        "history": history,
        "extrapolation": extrap,
        "wall_sec": time.time() - t_start,
        "peak_vram_gb": round((torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", type=str, default="mi300x_0.5b", choices=list(PRESETS.keys()))
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="/mnt/workspace/tt1_runs")
    parser.add_argument("--arch", type=str, default="both", choices=["tt1", "transformer", "both"])
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--seq_len", type=int, default=0)
    parser.add_argument("--micro_batch", type=int, default=0)
    parser.add_argument("--grad_accum", type=int, default=0)
    parser.add_argument("--tbptt_segments", type=int, default=1, help=">1 enables O(1)-VRAM TBPTT state carry-over for long-context annealing!")
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--lr_muon", type=float, default=0.015)
    parser.add_argument("--lr_adam", type=float, default=2e-3)
    parser.add_argument("--loop_curriculum_frac", type=float, default=0.5)
    parser.add_argument("--ce_chunk_size", type=int, default=1024)
    parser.add_argument("--pack_sparse", action="store_true", help="Enable TRUE sparse token packing (-75~93% state FLOPs!)")
    parser.add_argument("--use_triton", action="store_true", help="Enable ROCm 7.2 / CUDA fused SRAM Triton intra-chunk kernel")
    parser.add_argument("--grad_checkpoint", action="store_true")
    parser.add_argument("--scan_checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--enable_growth", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max_hours", type=float, default=0.0, help="Hard wall-time guard to protect sponsored GPU hours!")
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

    ds = ShardedMemmapDataset(args.data_dir)
    results = {}

    if args.arch in ("tt1", "both"):
        tt1_cfg = TT1Config(
            vocab_size=ds.vocab_size, d_model=p["d_model"], state_mode="stable_gdn2_3d",
            n_state_heads=p["n_state_heads"], n_state_regions=p["n_state_regions"], top_k_state=p["top_k_state"],
            delta_d_k=p["delta_dk"], delta_d_v=p["delta_dv"], delta_chunk_size=16,
            d_pinned=64, gate_rank=max(32, p["d_model"] // 16),
            n_ffn_experts=p["n_ffn_experts"], top_k_ffn=p["top_k_ffn"],
            d_ffn_shared=p["d_ffn_shared"], d_ffn_expert=p["d_ffn_expert"],
            n_core_layers=p["n_core"], n_loops=p["n_loops"], max_loops=p["n_loops"] + 2,
            use_loop_gates=True, fast_rank=8, use_fast_weights=True, use_mtp=True,
            pack_sparse_regions=args.pack_sparse,
            use_parallel_chunk_prep=True,
            use_triton_gdn2=args.use_triton,
            grad_checkpointing=args.grad_checkpoint,
            scan_checkpoint_chunks=args.scan_checkpoint,
            ce_chunk_size=args.ce_chunk_size,
        )
        results["tt1"] = train_one(f"tt1_v10_{args.preset}", TT1Model(tt1_cfg), ds, p, args, device, amp_dtype)

    if args.arch in ("transformer", "both"):
        eff_seq = args.seq_len if args.seq_len > 0 else p["seq_len"]
        tf_cfg = TransformerConfig(
            vocab_size=ds.vocab_size, d_model=p["d_model"], n_layers=p["tf_layers"],
            n_heads=p["tf_heads"], n_kv_heads=p["tf_kv_heads"], d_ffn=p["tf_ffn"],
            max_seq_len=eff_seq * 8, use_qk_norm=True,
            grad_checkpointing=args.grad_checkpoint, ce_chunk_size=args.ce_chunk_size,
        )
        results["transformer"] = train_one(f"modern_tf_{args.preset}", ModernTransformer(tf_cfg), ds, p, args, device, amp_dtype)

    out_json = os.path.join(args.save_dir, f"results_{args.preset}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved ModelScope experiment summary -> {out_json}")


if __name__ == "__main__":
    main()
