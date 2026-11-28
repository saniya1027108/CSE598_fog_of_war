# How to reproduce my entry

## Summary

- **Entry:** final submission (replace with final commit hash: `git rev-parse --short HEAD`)
- **Approach in two sentences:** an 893,803-parameter 27-plane Squeeze-and-Excitation ResNet (`SE-ResNet`) trained with multi-task Policy, Value, and Belief heads on two rounds of DAgger self-play (~913K positions) labelled by full-board Stockfish 16. At play time, the agent uses an immediate visible king-capture check followed by the policy head (no search, 0.0% of the FLOPs budget).
- **One command:** `WORKERS=32 bash reproduce.sh`

## 1. Environment

- Conda environment `fow` on ASU Sol (`bash scripts/sol/setup_env.sh`), or `pip install -e ".[baseline]"`.
- Stockfish 16: `bash scripts/get_stockfish.sh`, then `export STOCKFISH=...`.
- Hardware used: ASU Sol CPU partition (32 cores) for data generation and Sol class GPU partition (1 GPU) for training.

## 2. Data

All training data is generated from scratch by `baselines/imitation/generate_data.py` (nothing is downloaded).

| Step | Command | Output | Time and hardware |
| :--- | :--- | :--- | :--- |
| DAgger v1 (20,000 games, labelled by Stockfish 16 with move, value, and hidden-board belief targets) | `python baselines/imitation/generate_data.py --games 20000 --workers 32 --out data/dagger_v1 --seed 1 --selfplay-agent agents/baseline` | ~403K positions in `data/dagger_v1/` (32 shards) | ~25 min, 32 CPU cores |
| DAgger v2 (20,000 games using the intermediate Phase 2 agent) | `python baselines/imitation/generate_data.py --games 20000 --workers 32 --out data/dagger_v2 --seed 2 --selfplay-agent agents/phase2-repro` | ~510K positions in `data/dagger_v2/` (32 shards) | ~25 min, 32 CPU cores |
| Combine datasets | Symlink `data/dagger_v1/*.npz` and `data/dagger_v2/*.npz` into `data/dagger_all/` | ~913K positions (64 shards) | < 1 sec |

## 3. Training

`baselines/imitation/train.py` trains the 27-plane SE-ResNet with joint policy cross-entropy, value MSE (`val_weight=0.5`), and hidden-piece belief cross-entropy (`belief_weight=0.5`), saving the best validation checkpoint.

| Stage | Command | Seed | Time and hardware |
| :--- | :--- | :---: | :--- |
| Intermediate Phase 2 (DAgger v1) | `python baselines/imitation/train.py --data data/dagger_v1 --agent-dir submission --epochs 12 --seed 0 --device cuda` | 0 | ~5 min, 1 Sol GPU |
| Final Model (DAgger v1 + v2) | `python baselines/imitation/train.py --data data/dagger_all --agent-dir submission --epochs 15 --seed 0 --device cuda` | 0 | ~6 min, 1 Sol GPU |

## 4. Building `submission/`

`train.py` writes `submission/config.json` and `submission/weights/model.safetensors`. The inference and model code (`submission/agent.py`, `submission/features.py`, `submission/model.py`) is committed as-is.

## 5. Expected results

- `python -m fow.validate submission` prints `VALID`, with **893,803 parameters** (< 1M small-model bonus cap) and **~1.10×10⁸ max FLOPs per move** (0.0% of the 10¹² budget).
- Validation top-1 teacher match: **~51–52%** (51.8% in the submitted run, saved at epoch 9).
- Local arena ratings (`--games 100 --workers 4 --seed 20`):
  - vs. `bot:greedy` (1000) and `bot:guess-sf-4x500` (1060): **~1380 Elo** (~93/100 vs `bot:greedy`, ~83/100 vs `bot:guess-sf-4x500`).
  - vs. `bot:guess-sf-16x1000` (1225): **~1455 Elo [1389, 1526]** (~79/100).

## 6. Compute used in total

- **Data generation:** ~27 CPU core-hours (~50 min wall-clock on 32 cores across both DAgger rounds).
- **Training:** ~0.2 GPU-hours (~11 min wall-clock on 1 Sol GPU across both stages).
- **Total wall-clock time on Sol:** ~1 hour.

## 7. Known sources of variation

- **Data:** different `--workers` values split games across workers differently, causing minor dataset variation.
- **Intermediate self-play agent:** the submitted run used `agents/phase1-se` for DAgger v1; `reproduce.sh` starts from `agents/baseline` so replication requires zero pre-trained intermediate weights. Both produce comparable ~51–52% validation match and ~1450 Elo vs `bot:guess-sf-16x1000`.
- **Training & evaluation:** GPU nondeterminism and 100-game arena variance (±60–70 Elo) cause small run-to-run fluctuations within replication tolerance.