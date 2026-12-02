#!/bin/bash
#SBATCH -J fow-distill-belief
#SBATCH -q class
#SBATCH -p general
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o runs/%x-%j.out

set -euo pipefail
module load mamba/latest
source activate fow

python scripts/distill_belief.py \
  --data data/dagger_all \
  --student-dir agents/belief-init \
  --teacher-dir agents/rl-soup-1563 \
  --out-dir submission \
  --epochs 4

python -m fow.validate submission --device cpu