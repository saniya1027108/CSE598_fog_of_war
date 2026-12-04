#!/bin/bash
# GPU job: train the 980K SE-ResNet policy (channels=92, blocks=6) into submission/.
#SBATCH -J fow-train-980k
#SBATCH -q class
#SBATCH -p general
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o runs/%x-%j.out

set -euo pipefail
module load mamba/latest
source activate fow

python baselines/imitation/train.py \
  --data data/dagger_all \
  --agent-dir submission \
  --channels 92 \
  --blocks 6 \
  --epochs 15 \
  --batch 512 \
  --lr 2e-3 \
  --seed 0 \
  --device cuda

python -m fow.params submission
python -m fow.validate submission --device cuda