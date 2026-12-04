# Model card: belief-rl4-1688

- **Tournament device:** cpu
- **Name:** belief-rl4-1688 (Gated Belief-Conditioned SE-ResNet, no search)
- **Core model:** `model.py` 27-plane Squeeze-and-Excitation ResNet (`channels=96, blocks=5`, 893,803 trunk params) with a learned gated belief-fusion head (`belief_proj` + `belief_gate`, +45,408 params) and multi-task Policy, Value, and Belief heads; scores every (from, to) square pair
- **Parameters:** 939,211 as counted by `python -m fow.params submission` (< 1M small-model cap; includes all stored weights and batch-norm buffers)
- **Weight files and SHA-256:** `weights/model.safetensors`, `5b335c7cb9a4cf7ca973ebc606155ef55d0a55421ab0d80e61f32c5dbba1c771`
- **Input:** 27 planes; see `features.py`
- **Inference:** immediate visible king-capture check followed by the belief-conditioned policy head (no search; ~1.01×10⁸ mean / ~1.16×10⁸ max FLOPs per move, 0.0% of the 10¹² budget)
- **Training data:** ~913,000 positions from 40,000 games across two rounds of DAgger self-play (`data/dagger_v1` + `data/dagger_v2`), labelled by full-board Stockfish 16 with move, value, and hidden-board belief targets, followed by on-policy self-play rollouts during RL fine-tuning
- **Training:** supervised pretraining (`baselines/imitation/train.py`, 15 epochs) and belief distillation (`scripts/distill_belief.py`, 4 epochs, 91.1% teacher agreement), followed by four rounds of shaped PPO RL (`scripts/rl_finetune.py`, `--shape-coef 0.015`, `--kl-coef 0.06`, `--kl-refresh 40`) with same-basin 50/50 WARP weight averaging between Rounds 1 and 2
- **Training compute:** ~27 CPU core-hours (~50 min wall-clock on 32 ASU Sol CPU cores) for DAgger data generation; ~1.2 GPU-hours (~68 min wall-clock on 1 ASU Sol NVIDIA A100 GPU) for supervised training and RL fine-tuning
- **Benchmark rating:** **1688 Elo [1627, 1755]** (374.0 / 400, 93.5% win rate) vs. `bot:guess-sf-16x1000` (1225 fixed reference, `--games 400 --workers 4 --seed 99`)
- **How to reproduce:** `WORKERS=32 RL_WORKERS=8 bash reproduce.sh` (see `REPRODUCE.md`)
