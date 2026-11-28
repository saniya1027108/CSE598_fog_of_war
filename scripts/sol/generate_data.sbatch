#!/bin/bash
# CPU job: DAgger self-play + bot games, labelled with Stockfish move, value, and true enemy board.
#SBATCH -J fow-dagger
#SBATCH -q class
#SBATCH -p general
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o runs/%x-%j.out

set -euo pipefail
module load mamba/latest
source activate fow
export OMP_NUM_THREADS=1
export STOCKFISH=${STOCKFISH:?set STOCKFISH to your Stockfish binary}

python baselines/imitation/generate_data.py \
  --games 20000 \
  --workers 32 \
  --out data/dagger_v2 \
  --selfplay-agent agents/phase2-policy \
  --seed ${SEED:-2}