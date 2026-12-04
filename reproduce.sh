#!/usr/bin/env bash
# Reproduce submission/ end to end, from a fresh clone.
# Usage:
#   export STOCKFISH=/path/to/stockfish
#   WORKERS=32 RL_WORKERS=8 bash reproduce.sh
set -euo pipefail

WORKERS=${WORKERS:-32}
RL_WORKERS=${RL_WORKERS:-8}
DEVICE=${DEVICE:-$(python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")}
: "${STOCKFISH:?set STOCKFISH to your Stockfish binary (bash scripts/get_stockfish.sh)}"

echo "== 1. DAgger Round 1: 20,000 games using agents/baseline + reference bots"
python baselines/imitation/generate_data.py \
  --games 20000 \
  --workers "$WORKERS" \
  --out data/dagger_v1 \
  --seed 1 \
  --selfplay-agent agents/baseline

echo "== 2. Intermediate supervised training: 12 epochs on DAgger v1"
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

echo "== 5. Supervised pretraining: 15 epochs on combined ~913K positions"
python baselines/imitation/train.py \
  --data data/dagger_all \
  --agent-dir submission \
  --epochs 15 \
  --seed 0 \
  --device "$DEVICE"

rm -rf agents/repro-imitation
cp -r submission agents/repro-imitation

echo "== 6. RL Round 1 (150 iters, lr=3e-5 -> 5e-6)"
python scripts/rl_finetune.py \
  --init-dir agents/repro-imitation \
  --out-dir submission \
  --best-out agents/repro-rl1-best.safetensors \
  --iters 150 --games-per-iter 128 --workers "$RL_WORKERS" \
  --lr 3e-5 --min-lr 5e-6 --kl-coef 0.06 --kl-refresh 40 \
  --shape-coef 0.015 --seed 500

rm -rf agents/repro-rl1
cp -r submission agents/repro-rl1

echo "== 7. RL Round 2 (120 iters, lr=2e-5 -> 3e-6)"
python scripts/rl_finetune.py \
  --init-dir agents/repro-rl1 \
  --out-dir submission \
  --best-out agents/repro-rl2-best.safetensors \
  --iters 120 --games-per-iter 128 --workers "$RL_WORKERS" \
  --lr 2e-5 --min-lr 3e-6 --kl-coef 0.06 --kl-refresh 40 \
  --shape-coef 0.015 --seed 600

rm -rf agents/repro-rl2
cp -r submission agents/repro-rl2

echo "== 8. Same-basin 50/50 WARP weight soup (RL1 + RL2)"
python -c '
from safetensors.torch import load_file, save_file
w1 = load_file("agents/repro-rl1/weights/model.safetensors")
w2 = load_file("agents/repro-rl2/weights/model.safetensors")
soup = {k: 0.5 * w1[k] + 0.5 * w2[k] for k in w1}
save_file(soup, "submission/weights/model.safetensors")
'

rm -rf agents/repro-soup
cp -r submission agents/repro-soup

echo "== 9. Iterative WARP RL Round 3 (100 iters, lr=1.5e-5 -> 2e-6)"
python scripts/rl_finetune.py \
  --init-dir agents/repro-soup \
  --out-dir submission \
  --best-out agents/repro-rl3-best.safetensors \
  --iters 100 --games-per-iter 128 --workers "$RL_WORKERS" \
  --lr 1.5e-5 --min-lr 2e-6 --kl-coef 0.06 --kl-refresh 40 \
  --shape-coef 0.015 --seed 700

rm -rf agents/repro-rl3
cp -r submission agents/repro-rl3

echo "== 10. Iterative WARP RL Round 4 (100 iters, lr=1e-5 -> 1e-6)"
python scripts/rl_finetune.py \
  --init-dir agents/repro-rl3 \
  --out-dir submission \
  --best-out agents/repro-rl4-best.safetensors \
  --iters 100 --games-per-iter 128 --workers "$RL_WORKERS" \
  --lr 1e-5 --min-lr 1e-6 --kl-coef 0.06 --kl-refresh 40 \
  --shape-coef 0.015 --seed 800

echo "== 11. Validation & checksum"
python -m fow.validate submission --device cpu
sha256sum submission/weights/*.safetensors