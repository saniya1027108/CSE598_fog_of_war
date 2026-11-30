#!/bin/bash
#SBATCH --job-name=fow-rl-v2
#SBATCH --output=runs/fow-rl-v2-%j.out
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G

module load mamba/latest
source activate fow

python scripts/rl_finetune.py \
  --init-dir agents/rl-v1 \
  --out-dir submission \
  --best-out agents/rl-v2-best.safetensors \
  --iters 120 \
  --games-per-iter 128 \
  --workers 8 \
  --lr 5e-5 \
  --min-lr 1e-5 \
  --kl-coef 0.06 \
  --kl-refresh 40 \
  --shape-coef 0.015

python -m fow.validate submission --device cpu