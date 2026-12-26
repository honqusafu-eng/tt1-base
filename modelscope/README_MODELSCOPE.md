# tt-1-Base v1.0-ROCm — 魔搭（ModelScope）三机接力零浪费运行手册

专为魔搭三档实例设计：
- **Tier 0（长期免费 CPU：8 核 32 GB）**：训练 `64K` 中英代码 BPE 分词器 + 预处理二进制分片数据集（**`0` 消耗 GPU 时长**）。
- **Tier 1（免费 NVIDIA 24 GB GPU：36 小时，CUDA 13.0 + PyTorch 2.13）**：5 分钟 Triton 内核验毒 + `50M / 150M` 完整对照 Scaling Law 实验。
- **Tier 2（AMD MI300X 192 GB：100 小时，ROCm 7.2.3 + PyTorch 2.12）**：5 分钟 ROCm Triton 吞吐压测 + `0.5B` 对照 + **`1.2B` 旗舰过训 + `TBPTT` 长上下文退火**！

---

## Step 0：先在免费 CPU 实例查存储与解压代码（0 GPU 消耗）
```bash
df -h /mnt/workspace
cd /mnt/workspace
tar -xzf tt1_base.tar.gz
cd tt1_base
pip install -q datasets tiktoken tokenizers
export HF_ENDPOINT=https://hf-mirror.com
```

## Step 1：在免费 CPU 实例准备分词器与数据集（0 GPU 消耗）
```bash
# 1a. 自训 64K (65,536, 精确装入 uint16 省 50% 硬盘!) 中英代码 + Agent 专用词表
python modelscope/train_bpe_tokenizer.py \
  --out /mnt/workspace/tt1_data/tt1_bpe_64k.json \
  --vocab_size 65536 --samples 80000

# 1b. 先切 1B tokens FineWeb-Edu (~2.0 GB 磁盘) 给 36h NVIDIA 24G 做 Scaling Law 对照
python modelscope/prepare_data_cpu.py \
  --dataset fineweb_edu --tokenizer /mnt/workspace/tt1_data/tt1_bpe_64k.json \
  --max_tokens 1000000000 --max_gb 10 \
  --out_dir /mnt/workspace/tt1_data/fineweb_1b

# 1c. 再切 20B tokens 中英+代码混合语料 (~40 GB 磁盘，视 /mnt/workspace 剩余空间调 --max_gb) 给 100h MI300X
python modelscope/prepare_data_cpu.py \
  --dataset mixed_bilingual --tokenizer /mnt/workspace/tt1_data/tt1_bpe_64k.json \
  --max_tokens 20000000000 --max_gb 45 \
  --out_dir /mnt/workspace/tt1_data/mixed_20b
```

## Step 2：在免费 36h NVIDIA 24GB 实例上验通 Triton 内核 + 跑 50M/150M Scaling Law
```bash
cd /mnt/workspace/tt1_base

# 2a. 5 分钟真机核验 Triton SRAM 内核精度 + 吞吐加速比（必须先看到 ALL PASSED!）
python modelscope/bench_gpu_kernel.py

# 2b. 50M + 150M 完整对照 ModernTransformer（含 Loop Curriculum 1->2 圈解锁 + 1x~8x 外推！）
python modelscope/train_mi300x.py \
  --preset nv24g_50m --data_dir /mnt/workspace/tt1_data/fineweb_1b \
  --arch both --pack_sparse --use_triton --grad_checkpoint --compile \
  --steps 3000 --eval_every 300 --max_hours 4 --resume \
  --save_dir /mnt/workspace/tt1_runs

python modelscope/train_mi300x.py \
  --preset nv24g_150m --data_dir /mnt/workspace/tt1_data/fineweb_1b \
  --arch both --pack_sparse --use_triton --grad_checkpoint --compile \
  --steps 4000 --eval_every 400 --max_hours 10 --resume \
  --save_dir /mnt/workspace/tt1_runs
```

## Step 3：启动 100h AMD MI300X 192GB（ROCm 7.2.3 + PyTorch 2.12）满载冲刺！
```bash
cd /mnt/workspace/tt1_base

# 3a. 前 5 分钟必做：ROCm 7.2 MI300X Triton 精度 & 吞吐压测！
python modelscope/bench_gpu_kernel.py

# 3b. 第 1-15 小时：0.5B 对照 ModernTransformer（彻底锁死 Grant 申请书里的 Scaling Law 铁证！）
python modelscope/train_mi300x.py \
  --preset mi300x_0.5b --data_dir /mnt/workspace/tt1_data/mixed_20b \
  --arch both --pack_sparse --use_triton --grad_checkpoint --compile \
  --steps 8000 --eval_every 500 --max_hours 15 --resume \
  --save_dir /mnt/workspace/tt1_runs

# 3c. 第 16-90 小时：全速从零预训旗舰 tt-1-Base-1.2B（~1.2B 总参 / ~270M 激活，支持断点无损续训！）
python modelscope/train_mi300x.py \
  --preset mi300x_1.2b --data_dir /mnt/workspace/tt1_data/mixed_20b \
  --arch tt1 --pack_sparse --use_triton --grad_checkpoint --compile \
  --steps 80000 --eval_every 1000 --max_hours 24 --resume \
  --save_dir /mnt/workspace/tt1_runs

# 3d. 最后 5 小时：O(1) 显存 TBPTT 长上下文退火（2K x 8 = 16K 连续状态接力！）
python modelscope/train_mi300x.py \
  --preset mi300x_1.2b --data_dir /mnt/workspace/tt1_data/mixed_20b \
  --arch tt1 --pack_sparse --use_triton --grad_checkpoint \
  --seq_len 2048 --tbptt_segments 8 --micro_batch 8 --grad_accum 4 \
  --loop_curriculum_frac 0.0 --lr_muon 0.003 --lr_adam 4e-4 \
  --steps 82000 --eval_every 500 --max_hours 5 --resume \
  --save_dir /mnt/workspace/tt1_runs
```
