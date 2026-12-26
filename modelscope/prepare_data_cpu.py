"""Prepare Sharded Binary uint16 Memmap Pretraining Data on ModelScope's FREE CPU Instance!

Consumes 0.00 GPU hours! Auto-uses China-fast HF mirror (hf-mirror.com) and writes clean
fixed-size uint16 shards (`shard_0000.bin`, ...) + `val.bin` + `meta.json` with a hard `--max_gb`
disk safety guard so it never overflows `/mnt/workspace`.

Examples (on ModelScope free 8-core 32GB CPU instance):
  # 1) Fast 1B-token FineWeb-Edu cache (~2.0 GB disk) for 36h NVIDIA 24G Scaling Law:
  python modelscope/prepare_data_cpu.py --dataset fineweb_edu --max_tokens 1000000000 --out_dir /mnt/workspace/tt1_data/fineweb_1b

  # 2) 20B-token Bilingual + Code + Math mix (~40 GB disk) for 100h MI300X 1.2B run:
  python modelscope/prepare_data_cpu.py --dataset mixed_bilingual --tokenizer /mnt/workspace/tt1_data/tt1_bpe_64k.json --max_tokens 20000000000 --max_gb 45 --out_dir /mnt/workspace/tt1_data/mixed_20b
"""

import argparse
import json
import os
import time
from typing import Callable, List, Tuple

import numpy as np


def load_encoder(tokenizer_arg: str) -> Tuple[Callable[[str], List[int]], int, int, str]:
    """Return (encode_fn, eot_id, vocab_size, tok_desc)."""
    if tokenizer_arg != "gpt2" and os.path.exists(tokenizer_arg):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(tokenizer_arg)
        vs = tok.get_vocab_size()
        assert vs <= 65536, f"Tokenizer vocab {vs} exceeds uint16 max (65536)!"
        eot = tok.token_to_id("<|endoftext|>")
        if eot is None:
            eot = 0
        return (lambda s: tok.encode(s).ids), int(eot), int(vs), os.path.basename(tokenizer_arg)

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    return enc.encode_ordinary, int(enc.eot_token), 50257, "gpt2_tiktoken"


def stream_docs(dataset_name: str):
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from datasets import load_dataset

    if dataset_name == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        for row in ds:
            if row.get("text"):
                yield row["text"]
    elif dataset_name == "fineweb_edu":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for row in ds:
            if row.get("text"):
                yield row["text"]
    elif dataset_name == "mixed_bilingual":
        # Weighted round-robin stream: 55% FineWeb-Edu + 25% Chinese FineWeb-Edu + 20% Code/Math
        specs = [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 11),
            ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "text", 5),
            ("bigcode/starcoderdata", "python", "content", 4),
        ]
        iters = []
        for repo, cfg, col, weight in specs:
            try:
                ds = load_dataset(repo, name=cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
                iters.append([iter(ds), col, weight, repo])
                print(f"[Data] Connected stream: {repo} (weight={weight})")
            except Exception as e:
                print(f"[Data][WARN] Failed to open {repo}: {e}")
        assert iters, "No datasets could be opened! Check network / HF_ENDPOINT."
        while iters:
            for item in list(iters):
                it, col, weight, repo = item
                for _ in range(weight):
                    try:
                        row = next(it)
                        txt = row.get(col) or row.get("text") or row.get("content") or ""
                        if txt:
                            yield txt
                    except StopIteration:
                        iters.remove(item)
                        break
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="fineweb_edu", choices=["tinystories", "fineweb_edu", "mixed_bilingual"])
    parser.add_argument("--tokenizer", type=str, default="gpt2", help="'gpt2' or path to custom tt1_bpe_64k.json")
    parser.add_argument("--out_dir", type=str, default="/mnt/workspace/tt1_data/fineweb_edu")
    parser.add_argument("--max_tokens", type=int, default=1_000_000_000)
    parser.add_argument("--shard_tokens", type=int, default=100_000_000, help="Tokens per .bin shard (100M = 200 MB)")
    parser.add_argument("--val_tokens", type=int, default=4_000_000)
    parser.add_argument("--max_gb", type=float, default=60.0, help="Hard disk budget guard (GB)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    encode_fn, eot, vocab_size, tok_name = load_encoder(args.tokenizer)

    max_tokens_by_disk = int((args.max_gb * 1e9) // 2)
    target_train = min(args.max_tokens, max(1_000_000, max_tokens_by_disk - args.val_tokens))
    print(f"[Data] Dataset={args.dataset} | Tokenizer={tok_name} (V={vocab_size}) | Target={target_train/1e6:.1f}M train + {args.val_tokens/1e6:.1f}M val (~{(target_train+args.val_tokens)*2/1e9:.2f} GB)")

    t0 = time.time()
    val_buf: List[int] = []
    shard_buf: List[int] = []
    val_written = False
    shard_idx = 0
    total_train_written = 0
    shards: List[str] = []

    val_path = os.path.join(args.out_dir, "val.bin")

    for doc in stream_docs(args.dataset):
        ids = encode_fn(doc)
        ids.append(eot)

        if not val_written:
            val_buf.extend(ids)
            if len(val_buf) >= args.val_tokens:
                np.array(val_buf[: args.val_tokens], dtype=np.uint16).tofile(val_path)
                leftover = val_buf[args.val_tokens :]
                val_buf.clear()
                val_written = True
                shard_buf.extend(leftover)
                print(f"  [VAL] Wrote {args.val_tokens/1e6:.2f}M tokens -> {val_path}")
            continue

        shard_buf.extend(ids)
        while len(shard_buf) >= args.shard_tokens and total_train_written < target_train:
            take = min(args.shard_tokens, target_train - total_train_written)
            sp = os.path.join(args.out_dir, f"shard_{shard_idx:04d}.bin")
            np.array(shard_buf[:take], dtype=np.uint16).tofile(sp)
            shards.append(os.path.basename(sp))
            del shard_buf[:take]
            total_train_written += take
            shard_idx += 1
            rate = total_train_written / max(time.time() - t0, 1e-3) / 1e6
            print(f"  [SHARD {shard_idx:04d}] Total {total_train_written/1e6:7.1f}M / {target_train/1e6:.1f}M toks ({rate:.2f}M tok/s)")

        if total_train_written >= target_train:
            break

    if shard_buf and total_train_written < target_train:
        take = min(len(shard_buf), target_train - total_train_written)
        sp = os.path.join(args.out_dir, f"shard_{shard_idx:04d}.bin")
        np.array(shard_buf[:take], dtype=np.uint16).tofile(sp)
        shards.append(os.path.basename(sp))
        total_train_written += take

    meta = {
        "dataset": args.dataset,
        "tokenizer": tok_name,
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "val_file": "val.bin",
        "val_tokens": args.val_tokens,
        "train_shards": shards,
        "total_train_tokens": total_train_written,
    }
    meta_path = os.path.join(args.out_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[DONE] Saved {len(shards)} shards ({total_train_written/1e6:.1f}M train toks) -> {meta_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
