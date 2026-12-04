# How to reproduce my entry

## Summary

- **Entry:** final submission (`agents/belief-rl4-1688`; replace with final commit hash from `git rev-parse --short HEAD`)
- **Approach in two sentences:** a 939,211-parameter 27-plane Squeeze-and-Excitation ResNet (`SE-ResNet`) with a learned gated belief-fusion head (`belief_proj` + `belief_gate`), pretrained via two rounds of Stockfish 16 DAgger imitation (~913K positions) and fine-tuned through four rounds of shaped PPO reinforcement learning with same-basin WARP weight averaging. At play time, the agent uses an immediate visible king-capture check followed by the belief-conditioned policy head (no search, 0.0% of the FLOPs budget).
- **One command:** `WORKERS=32 RL_WORKERS=8 bash reproduce.sh`

## 1. Environment

- Conda environment `fow` on ASU Sol (`bash scripts/sol/setup_env.sh`), or `pip install -e ".[baseline]"`.
- Stockfish 16: `bash scripts/get_stockfish.sh`, then `export STOCKFISH=...`.
- Hardware used: ASU Sol CPU partition (32 cores) for DAgger data generation and Sol class GPU partition (1 NVIDIA A100 GPU, 8 CPUs, 24 GB RAM) for supervised training and RL fine-tuning.

## 2. Data

All supervised training data is generated from scratch by `baselines/imitation/generate_data.py` (nothing is downloaded). RL fine-tuning generates self-play rollouts on the fly.

| Step | Command | Output | Time and hardware |
| :--- | :--- | :--- | :--- |
| DAgger v1 (20,000 games, labelled by Stockfish 16 with move, value, and hidden-board belief targets) | `python baselines/imitation/generate_data.py --games 20000 --workers 32 --out data/dagger_v1 --seed 1 --selfplay-agent agents/baseline` | ~403K positions in `data/dagger_v1/` (32 shards) | ~25 min, 32 CPU cores |
| DAgger v2 (20,000 games using the intermediate Phase 2 agent) | `python baselines/imitation/generate_data.py --games 20000 --workers 32 --out data/dagger_v2 --seed 2 --selfplay-agent agents/phase2-repro` | ~510K positions in `data/dagger_v2/` (32 shards) | ~25 min, 32 CPU cores |
| Combine datasets | Symlink `data/dagger_v1/*.npz` and `data/dagger_v2/*.npz` into `data/dagger_all/` | ~913K positions (64 shards) | < 1 sec |

## 3. Training

Training proceeds in two phases:
1. **Supervised Pretraining (`baselines/imitation/train.py`):** trains the 27-plane gated belief-conditioned `SE-ResNet` with joint policy cross-entropy, value MSE (`val_weight=0.5`), and hidden-piece belief cross-entropy (`belief_weight=0.5`).
2. **Iterative WARP RL Fine-Tuning (`scripts/rl_finetune.py`):** four rounds of shaped PPO (`--games-per-iter 128`, `--kl-coef 0.06`, `--kl-refresh 40`, `--shape-coef 0.015`) with a same-basin 50/50 weight soup (`safetensors.torch`) between Rounds 1 and 2.

| Stage | Command / Recipe | Seed | Time and hardware |
| :--- | :--- | :---: | :--- |
| Intermediate Supervised (DAgger v1) | `python baselines/imitation/train.py --data data/dagger_v1 --agent-dir submission --epochs 12 --seed 0 --device cuda` | 0 | ~5 min, 1 Sol GPU |
| Full Supervised (DAgger v1 + v2) | `python baselines/imitation/train.py --data data/dagger_all --agent-dir submission --epochs 15 --seed 0 --device cuda` | 0 | ~6 min, 1 Sol GPU |
| RL Round 1 | `python scripts/rl_finetune.py --init-dir agents/repro-imitation --out-dir submission --iters 150 --lr 3e-5 --min-lr 5e-6 --kl-coef 0.06 --kl-refresh 40 --shape-coef 0.015 --seed 500` | 500 | ~18 min, 1 Sol A100 |
| RL Round 2 | `python scripts/rl_finetune.py --init-dir agents/repro-rl1 --out-dir submission --iters 120 --lr 2e-5 --min-lr 3e-6 --kl-coef 0.06 --kl-refresh 40 --shape-coef 0.015 --seed 600` | 600 | ~15 min, 1 Sol A100 |
| Same-Basin WARP Soup | 50/50 parameter average of `agents/repro-rl1` and `agents/repro-rl2` saved to `agents/repro-soup` | — | < 5 sec, CPU |
| Iterative WARP RL Round 3 | `python scripts/rl_finetune.py --init-dir agents/repro-soup --out-dir submission --iters 100 --lr 1.5e-5 --min-lr 2e-6 --kl-coef 0.06 --kl-refresh 40 --shape-coef 0.015 --seed 700` | 700 | ~12 min, 1 Sol A100 |
| Iterative WARP RL Round 4 | `python scripts/rl_finetune.py --init-dir agents/repro-rl3 --out-dir submission --iters 100 --lr 1e-5 --min-lr 1e-6 --kl-coef 0.06 --kl-refresh 40 --shape-coef 0.015 --seed 800` | 800 | ~12 min, 1 Sol A100 |

## 4. Building `submission/`

`train.py` and `scripts/rl_finetune.py` write `submission/config.json` and `submission/weights/model.safetensors`. The inference and model code (`submission/agent.py`, `submission/features.py`, `submission/model.py`) is committed as-is.

## 5. Expected results

- `python -m fow.validate submission --device cpu` prints `VALID`, with **939,211 parameters** (< 1M small-model cap) and **~1.01×10⁸ mean / ~1.16×10⁸ max FLOPs per move** (0.0% of the 10¹² budget).
- Local arena rating against `bot:guess-sf-16x1000` (1225 fixed reference, `--games 400 --workers 4 --seed 99`):
  - **1688 Elo `[1627, 1755]`** (**374.0 / 400**, 93.5% win rate).
- Progression across checkpoints (for reference):
  - RL Round 1 (`belief-rl-1579`): **1579 Elo** (`177.0 / 200`, seed 20)
  - RL Round 2 (`belief-rl2-1588`): **1588 Elo** (`178.0 / 200`, seed 20)
  - Same-basin WARP Soup (`belief-soup-1606`): **1606 Elo** (`180.0 / 200`, seed 20) / **1588 Elo** (`356.0 / 400`, seed 99)
  - Iterative WARP RL Round 3 (`belief-rl3-1681`): **1681 Elo** (`373.0 / 400`, seed 99)
  - Iterative WARP RL Round 4 (`belief-rl4-1688`, final): **1688 Elo** (`374.0 / 400`, seed 99)

## 6. Compute used in total

- **Data generation:** ~27 CPU core-hours (~50 min wall-clock on 32 cores across both DAgger rounds).
- **Training (supervised + 4 RL rounds):** ~1.2 GPU-hours (~68 min wall-clock on 1 Sol A100 GPU).
- **Total wall-clock time on Sol:** ~2 hours.

## 7. Known sources of variation

- **Bootstrapping path:** the submitted checkpoint was bootstrapped from an 893,803-parameter RL soup (`agents/rl-soup-1563`) via zero-init weight transfer and 4 epochs of KL distillation (`scripts/distill_belief.py`, 91.1% teacher agreement) before running RL Rounds 1–4. `reproduce.sh` trains the 939,211-parameter architecture end-to-end from scratch so reproduction requires zero pre-trained intermediate weights.
- **Data & self-play workers:** different `--workers` / `--rl-workers` values split games across workers differently, causing minor dataset and rollout variation.
- **Training & evaluation:** GPU nondeterminism, RL rollout stochasticity, and 400-game arena variance (±50–65 Elo 95% CI) cause normal run-to-run fluctuations within replication tolerance.