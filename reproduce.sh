#!/usr/bin/env bash
# Reproduce submission/ end to end, from a fresh clone.
# Usage:
#   export STOCKFISH=/path/to/stockfish
#   WORKERS=32 bash reproduce.sh
set -euo pipefail

WORKERS=${WORKERS:-32}
DEVICE=${DEVICE:-$(python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")}
: "${STOCKFISH:?set STOCKFISH to your Stockfish binary (bash scripts/get_stockfish.sh)}"

echo "== 1. DAgger Round 1: 20,000 games using agents/baseline + reference bots"
python baselines/imitation/generate_data.py \
  --games 20000 \
  --workers "$WORKERS" \
  --out data/dagger_v1 \
  --seed 1 \
  --selfplay-agent agents/baseline

echo "== 2. Intermediate training: 12 epochs on DAgger v1"
python baselines/imitation/train.py \
  --data data/dagger_v1 \
  --agent-dir submission \
  --epochs 12 \
  --seed 0 \
  --device "$DEVICE"

rm -rf agents/phase2-repro
cp -r submission agents/phase2-repro

echo "== 3. DAgger Round 2: 20,000 games using intermediate Phase 2 agent"
python baselines/imitation/generate_data.py \
  --games 20000 \
  --workers "$WORKERS" \
  --out data/dagger_v2 \
  --seed 2 \
  --selfplay-agent agents/phase2-repro

echo "== 4. Combine DAgger v1 + v2 into data/dagger_all"
rm -rf data/dagger_all
mkdir -p data/dagger_all
ln -sf "$(pwd)"/data/dagger_v1/*.npz data/dagger_all/
ln -sf "$(pwd)"/data/dagger_v2/*.npz data/dagger_all/

echo "== 5. Final training: 15 epochs on combined ~900K positions"
python baselines/imitation/train.py \
  --data data/dagger_all \
  --agent-dir submission \
  --epochs 15 \
  --seed 0 \
  --device "$DEVICE"

echo "== 6. Validation & checksum"
python -m fow.validate submission --device "$DEVICE"
sha256sum submission/weights/*.safetensors