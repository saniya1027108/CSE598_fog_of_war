#!/bin/bash
#SBATCH --job-name=fow-belief-rl3
#SBATCH --output=runs/fow-belief-rl3-%j.out
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G

module load mamba/latest
source activate fow

python scripts/rl_finetune.py \
  --init-dir agents/belief-soup-1606 \
  --out-dir submission \
  --best-out agents/belief-rl3-best.safetensors \
  --iters 100 \
  --games-per-iter 128 \
  --workers 8 \
  --lr 1.5e-5 \
  --min-lr 2e-6 \
  --kl-coef 0.06 \
  --kl-refresh 40 \
  --shape-coef 0.015 \
  --seed 700

python -m fow.validate submission --device cpu