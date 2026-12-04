# Project journal

One entry per experiment or decision, newest at the bottom. Write it as you go, not at the end.
This is where the evidence for your grade lives (see docs/GRADING.md).

## Template

### YYYY-MM-DD: short title
- **Question / hypothesis:** what you expect and why.
- **Commit:** the commit hash the experiment ran at, and what you changed.
- **Setup:** data, model size, training compute (GPU-hours), games played for evaluation.
- **Result:** numbers with intervals (for example `fow.arena` ratings), plus anything you saw in games.
- **Decision:** what you will do next, and why.
- **AI help:** what an assistant did for this entry, if anything.

---

### 2026-10-25: reproduced the baseline

- **Question / hypothesis:** the shipped baseline should land near its published local rating of 1217 when played against `bot:greedy` and `bot:guess-sf-4x500`.
- **Commit:** `64c4157` (template checkout). No agent code or weights were changed.
- **Setup:** `python -m fow.arena agents/baseline bot:greedy bot:guess-sf-4x500 --games 100 --workers 4 --seed 0` on CPU. Stockfish 19 for the guess bot. 0 GPU-hours. The network is the shipped 314,057-parameter policy.
- **Result:** 77/100 against `bot:greedy`, 68/100 against `bot:guess-sf-4x500`. Every game ended by king capture. Fitted rating **1200 [1144, 1267]**. The published 1217 is inside that interval. Reference ratings stayed pinned (greedy 1000, guess-sf-4x500 1060).
- **Decision:** first training run is more imitation data with the same network (PLAN.md idea 1). Do not change the architecture until that comparison is done.

### 2026-11-14: more imitation data, same network

- **Question / hypothesis:** the same 314K policy, trained on about five times as many full-board Stockfish labels, should beat the shipped baseline.
- **Commit:** code unchanged from the proposal commit. New weights are in `agents/more-data/` and are not in `submission/` yet.
- **Setup:** `generate_data.py --games 20000 --workers 8 --out data/imitation_20k --seed 0` (404,274 positions, about 19 minutes, CPU, Stockfish 19). Then `train.py --data data/imitation_20k --agent-dir agents/more-data --epochs 8 --seed 0` (about 23 minutes, CPU). Evaluation: 100 games each against `bot:greedy` and `bot:guess-sf-4x500` with `--seed 1`, and 200 games against `agents/baseline` with `--seed 1`.
- **Result:** every game ended by king capture.

Training (`agents/more-data`, 404,274 positions, 8 epochs):

| Epoch | Train loss | Validation match with teacher | Time |
|---|---:|---:|---:|
| 1 | 2.454 | 36.7% | 168 s |
| 2 | 2.157 | 38.5% | 172 s |
| 3 | 2.092 | 39.5% | 166 s |
| 4 | 2.041 | 40.0% | 165 s |
| 5 | 1.983 | 40.3% | 165 s |
| 6 | 1.909 | 40.7% | 166 s |
| 7 | 1.824 | 40.6% | 170 s |
| 8 | 1.763 | 40.6% | 165 s |

Matches (100 games each against the reference bots, seed 1; 200-game head-to-head, seed 1):

| | Baseline | This run |
|---|---:|---:|
| Teacher match on held-out positions | 39.4% | 40.6% |
| vs `bot:greedy` | 77 / 100 | 85 / 100 |
| vs `bot:guess-sf-4x500` | 68 / 100 | 82 / 100 |
| Rating (95% interval) | 1200 [1144, 1267] | 1313 [1256, 1386] |
| Head-to-head score | 100 / 200 | 100 / 200 |
- **Decision:** the direct match does not favor the new weights. The reference-bot rating is higher. Next is a longer head-to-head before deciding whether this run becomes `entry-1`, then idea 2 (fog-consistent labels).

### 2026-11-16: vote across boards that still fit what was seen

- **Question / hypothesis:** the Nov 14 run showed that five times as many full-board labels did not win a head-to-head. The network may already be fine, and the miss may be that it is asked about one foggy board. Sampling several hidden placements that are still legal given what the agent has seen, and voting with the same network, should beat `submission/` without another training run.
- **Why this approach:** more of the same imitation recipe had plateaued. A second training run was not worth it before the pre-tournament. This change leaves the 314K weights alone and only changes the decision at play time. No engine is called. Eight placements are drawn from the pieces still unaccounted for, preferring squares where a piece was last seen. Each sample is scored by the baseline network, and the legal move with the most votes is played. A visible enemy king is taken immediately.
- **Commit:** new agent in `agents/belief-vote/`. Weights and architecture are copied from the baseline. `submission/` was not replaced.
- **Setup:** all matches used 4 workers on CPU. Two ways of showing a guessed piece to the network were measured. In the first, guessed pieces were written into the memory planes. In the second, they were treated as pieces the agent can see now. The real observation was always included as one of the votes.

| Match | Command settings | Score for belief-vote | Rating |
|---|---|---:|---|
| 200 games vs `submission/` | `--workers 4 --seed 2`, memory planes | 100.5 / 200 | opponent −1 [−45, 40] |
| 100 games vs `bot:greedy` | `--workers 4 --seed 2`, memory planes | 77 / 100 | 1217 [1174, 1264] |
| 100 games vs `bot:guess-sf-4x500` | `--workers 4 --seed 2`, memory planes | 72 / 100 | same rating as the row above |
| 40 games vs `submission/` | `--workers 4 --seed 3`, guessed pieces treated as visible | 20.5 / 40 | opponent −7 [−106, 81] |

200 games against `submission/` (`--workers 4 --seed 2`), then the reference-bot match starting underneath:

![200-game head-to-head, belief-vote 100.5/200 against submission](journal/belief-vote-200-partial.png)

The same run after the reference-bot games finished: 77/100 against `bot:greedy`, 72/100 against `bot:guess-sf-4x500`, rating 1217 [1174, 1264].

![Full 4-worker run: head-to-head and both reference bots](journal/belief-vote-200-and-bots.png)

40 games against `submission/` with guessed pieces treated as visible (`--workers 4 --seed 3`): 20.5/40.

![40-game screen, belief-vote 20.5/40 against submission](journal/belief-vote-40.png)

- **Result:** neither encoding separates from the baseline. The reference-bot rating, 1217 [1174, 1264], sits on top of the baseline's 1200 [1144, 1267]. One game in the 200-game match and one in the 40-game match ended by the 100-ply rule; the rest ended by king capture.
- **Decision:** `submission/` stays the shipped network. Voting over guessed boards did not raise strength, so it will not be the pre-tournament entry. The more-data network remains the only run with a higher reference-bot rating, and it still needs a longer head-to-head before it replaces the entry.


### 2026-11-27: Phase 1 SE-ResNet (882K) on Sol GPU

- **Question / hypothesis:** scaling the trunk from 314K (`channels=64, blocks=4`) to ~882K (`channels=96, blocks=5` with Squeeze-and-Excitation blocks) and adding an immediate visible king-capture override should improve validation teacher agreement and Elo while staying under the 1M small-model bonus cap.
- **Commit:** *(will be this commit)* — updated `submission/model.py`, `submission/agent.py`, and `scripts/sol/train.sbatch`.
- **Setup:** regenerated 405,337 positions (32 shards) on Sol CPUs using Stockfish 16 (`fow-data-2530880`). Trained 12 epochs on 1 Sol GPU (`fow-train-2531172`, batch 512, lr 2e-3, ~9s/epoch, <0.05 GPU-hours). Evaluated 100 games each vs `bot:greedy`, `bot:guess-sf-4x500`, and `agents/baseline` (`--seed 10`).
- **Result:** 882,531 parameters, `fow.validate` passed (max 1.09e8 FLOPs/move). Validation teacher match peaked at **42.2%** (epochs 6–7) before overfitting to **40.9%** at epoch 12 (train loss 1.072). Arena: 77/100 vs `bot:greedy`, 76/100 vs `bot:guess-sf-4x500`, fitted rating **1236 [1178, 1294]**. Head-to-head vs `agents/baseline` was 0/100 because both agents are deterministic and replayed the same two lines.
- **Decision:** GPU pipeline works and SE-ResNet raised peak validation accuracy (42.2% vs 40.6%), but saving the final epoch caused overfitting and weak-bot data still caps Elo. Next is Phase 2: best-checkpoint saving, richer `features.py`, Value + Belief heads, and DAgger self-play data.
- **AI help:** Helped with research on how to improve the ELO ratings and implementing SE-ResNet.


### 2026-11-27: Phase 2 Multi-Task SE-ResNet (27 Planes) + DAgger v1

- **Question / hypothesis:** adding remaining enemy piece counts (22 → 27 planes), joint Value + Belief auxiliary heads, best-validation checkpoint saving, and DAgger self-play data (`agents/phase1-se`) should eliminate Phase 1 overfitting, raise teacher agreement, and significantly improve Elo while staying under the 1M small-model bonus cap.
- **Commit:** *(this commit)* — updated `submission/features.py`, `submission/model.py`, `submission/agent.py`, `baselines/imitation/generate_data.py`, `baselines/imitation/train.py`, `scripts/sol/generate_data.sbatch`, and `scripts/sol/train.sbatch`.
- **Setup:** generated 403,446 DAgger positions across 32 CPU workers (`data/dagger_v1`, self-play with `agents/phase1-se` + reference bots, labelled with Stockfish 16 move, centipawn value, and true hidden enemy board). Trained 12 epochs on 1 Sol GPU (`fow-train-2536712`, batch 512, lr 2e-3, `val_weight=0.5`, `belief_weight=0.5`, ~25s/epoch). Evaluated 100 games each vs `bot:greedy` and `bot:guess-sf-4x500` (`--seed 20`).
- **Result:** 893,803 parameters (`fow.validate` passed; max 1.10e8 FLOPs/move, 0.0% of budget). Best validation teacher match jumped to **49.6%** (saved at epoch 6). Arena rating rose to **1386 [1321, 1467]** (+150 Elo over Phase 1).

| Metric | Phase 1 (SE-ResNet, 22 planes) | Phase 2 (Multi-Task + DAgger, 27 planes) | Change |
| :--- | :--- | :--- | :--- |
| **Dataset** | `data/imitation` (405,337 pos) | `data/dagger_v1` (403,446 pos) | DAgger self-play |
| **Parameters** | 882,531 | 893,803 | +11,272 (<1M cap) |
| **Val Teacher Match** | 42.2% peak (40.9% saved) | **49.6%** (best checkpoint saved) | **+7.4%** (+8.7% saved) |
| **vs. `bot:greedy`** | 77.0 / 100 | **89.0 / 100** | **+12.0** |
| **vs. `bot:guess-sf-4x500`** | 76.0 / 100 | **88.0 / 100** | **+12.0** |
| **Arena Rating (95% CI)** | 1236 [1178, 1294] | **1386 [1321, 1467]** | **+150 Elo** |
| **Max FLOPs / Move** | 1.09e+08 (0.0% budget) | 1.10e+08 (0.0% budget) | +0.01e+08 |

- **Decision:** strong validation and Elo gain (+150 Elo) while keeping the <1M parameter bonus. Next is Phase 3: utilizing the newly trained Value and Belief heads in `submission/agent.py` for neural lookahead search.

### 2026-11-28: Phase 3 Neural Lookahead Ablation & DAgger v2 (913K Positions)

#### Part A: 1-Ply Belief-Sampled Lookahead Ablation
- **Question / hypothesis:** using the trained Value and Belief heads in `submission/agent.py` for 1-ply belief-sampled lookahead (Idea 3 from `PLAN.md`) should avoid hidden king-capture blunders and improve Elo over policy-only play.
- **Setup:** tested 1-ply lookahead on the Phase 2 weights (`893,803` params) with deterministic seeded sampling (`fow.validate` passed; max `2.75e+09` FLOPs/move, 0.3% of budget). Evaluated 100 games each vs `bot:greedy` and `bot:guess-sf-4x500` (`--seed 20`) across two hyperparameter settings.
- **Result:**

| Variant | vs. `bot:greedy` | vs. `bot:guess-sf-4x500` | Arena Rating (95% CI) |
| :--- | ---: | ---: | ---: |
| Phase 2 (Policy-only) | 89.0 / 100 | 88.0 / 100 | 1386 [1321, 1467] |
| Phase 3 (`w=1.5, M=4, K=6`) | 87.0 / 100 | 86.0 / 100 | 1354 [1296, 1440] |
| Phase 3 (`w=0.35, M=8, K=4`) | 90.0 / 100 | 87.0 / 100 | 1386 [1326, 1493] |

- **Decision:** the confidence intervals completely overlap and policy-only is faster and simpler, so I reverted `submission/agent.py` to the Phase 2 policy-only version.

---

#### Part B: DAgger v2 (Combined 913K Positions)
- **Question / hypothesis:** generating a second DAgger round (`data/dagger_v2`) using the stronger 1386 Elo `agents/phase2-policy` and training on the combined dataset (`dagger_v1` + `dagger_v2`) should raise teacher agreement and Elo against stronger opponents.
- **Commit:** *(this commit)* — updated `submission/weights/model.safetensors`, `scripts/sol/generate_data.sbatch`, and `scripts/sol/train.sbatch`.
- **Setup:** generated 20,000 DAgger v2 games on 32 Sol CPUs (`fow-dagger-2667066`, `--seed 2`) and combined with `dagger_v1` via symlinks (`data/dagger_all`: **913,562 positions**, 64 shards, 867,884 train / 45,678 val). Trained 15 epochs on 1 Sol GPU (`fow-train-2667175`, ~24s/epoch). Evaluated 100 games each vs `bot:greedy`, `bot:guess-sf-4x500`, and `bot:guess-sf-16x1000` (`--seed 20`).
- **Result:** 893,803 parameters (`fow.validate` passed; max `1.10e+08` FLOPs/move, 0.0% of budget). Best validation teacher match rose to **51.8%** (saved at epoch 9). Against the strongest reference bot (`bot:guess-sf-16x1000`, 1225 Elo), DAgger v2 jumped **+107 Elo** over Phase 2.

| Metric | Phase 2 (DAgger v1, 403K) | DAgger v2 (Combined, 913K) | Change |
| :--- | ---: | ---: | ---: |
| **Val Teacher Match** | 49.6% | **51.8%** | **+2.2%** |
| **vs. `bot:greedy` (1000)** | 89.0 / 100 | **93.0 / 100** | **+4.0** |
| **vs. `bot:guess-sf-4x500` (1060)** | **88.0 / 100** | 83.0 / 100 | -5.0 |
| **vs. `bot:guess-sf-16x1000` (1225)** | 67.0 / 100 | **79.0 / 100** | **+12.0** |
| **Elo vs. `guess-sf-16x1000` (95% CI)** | 1348 [1281, 1416] | **1455 [1389, 1526]** | **+107 Elo** |
| **Parameters** | 893,803 | 893,803 | 0 (<1M cap) |

- **Decision:** lock in DAgger v2 weights in `submission/` as the current best model (**1455 Elo** vs `bot:guess-sf-16x1000`, <1M parameter bonus intact). 

#### Part C: HL-Gauss Distributional Value Head + 2-Ply Belief-Sampled Search Ablation
- **Question / hypothesis:** replacing scalar MSE with a 31-bin HL-Gauss distributional value head and running a 2-ply belief-sampled minimax search (`top_k=4`, `M=6` sampled boards, `opp_top_r=2` replies, `value_weight=0.6`) should improve value calibration and tactical play over policy-only inference while staying under the 1M parameter cap.
- **Setup:** modified `submission/model.py` to output 31 categorical value bins over `[-1, 1]` and retrained for 15 epochs on `data/dagger_all` (913,562 positions, `fow-train-2667542`). Implemented 2-ply belief-sampled search in `submission/agent.py` using `net.expected_value()` and validated determinism/FLOPs (`fow.validate` passed; 895,784 params; max `7.92e+09` FLOPs/move, 0.8% of budget). Evaluated 100 games vs `bot:guess-sf-16x1000` (`--seed 20`).
- **Result:**

| Variant | Val Match | vs. `bot:guess-sf-16x1000` | Arena Rating (95% CI) | Params | Max FLOPs |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DAgger v2 (Policy-only) | **51.8%** | **79.0 / 100** | **1455 [1389, 1526]** | 893,803 | 0.0% |
| HL-Gauss + 2-Ply Search | 51.5% | 73.0 / 100 | 1398 [1332, 1476] | 895,784 | 0.8% |

- **Decision:** HL-Gauss cross-entropy slightly reduced policy validation accuracy (51.8% -> 51.5%) due to trunk capacity trade-offs, and pessimistic minimax backup over sampled hidden boards underperformed policy-only play by 57 Elo. Reverted `submission/` and `baselines/imitation/train.py` to lock in the **DAgger v2 policy-only** champion (**1455 Elo** vs `bot:guess-sf-16x1000`, **893,803 parameters**).

---

### 2026-11-29: KL-Anchored Self-Play PPO (RL-v1 & RL-v2) & Info-Gain Ablation

#### Part A: RL-v1 (KL-Anchored Self-Play PPO)
- **Question / hypothesis:** fine-tuning the 893,803-parameter DAgger v2 policy (`agents/pre-rl`, 1455 Elo) with KL-anchored PPO against a mix of frozen self, current self, and `bot:guess-sf-4x500` should improve Fog-of-War tactical play beyond supervised imitation without policy collapse.
- **Setup:** implemented `scripts/rl_finetune.py` (using `spawn` multiprocessing to avoid CUDA fork deadlocks) and ran 30 iterations × 64 games (~1,920 games, `fow-rl-2708977`) on 1 Sol GPU + 8 CPUs (`lr=5e-5`, `kl_coef=0.08`, opponent mix: 50% frozen ref, 25% self-play, 25% `bot:guess-sf-4x500`). Evaluated 100 games vs `bot:guess-sf-16x1000` (`--seed 20`).
- **Result:** value loss dropped from `0.58` to `0.39` with KL staying tightly bounded (`0.02–0.06`). Arena score jumped to **83.0 / 100** (**1500 Elo [1416, 1587]**), a **+45 Elo** gain over DAgger v2.
- **Decision:** validated (`893,803` params) and froze checkpoint as `agents/rl-v1`.

---

#### Part B: RL-v2 (Moving-Magnet KL PPO + Rolling Opponent Pool + Material Shaping)
- **Question / hypothesis:** scaling PPO from `agents/rl-v1` with a rolling pool of past checkpoints (preventing strategic cycling), a stronger curriculum (`bot:guess-sf-16x1000`), light material reward shaping (`±0.015` per pawn-equivalent), and periodic KL-anchor refreshes ("moving magnet") should push Elo significantly past 1500.
- **Commit:** *(this commit)* — updated `submission/weights/model.safetensors`, `scripts/rl_finetune.py`, `scripts/sol/rl.sbatch`, and `journal.md`.
- **Setup:** trained 120 iterations × 128 games (15,360 games, `fow-rl-v2-2709814`, reproduced on `fow-rl-v2-2710582`) on 1 Sol GPU + 8 CPUs (~15 min). Opponent mix: 35% rolling pool (last 5 snapshots, updated every 20 iters), 25% current self, 20% `bot:guess-sf-4x500`, 20% `bot:guess-sf-16x1000`. Cosine LR decay (`5e-5 -> 1e-5`), `kl_coef=0.06` with anchor refresh every 40 iters, `shape_coef=0.015`, `gamma=0.995`, `lam=0.95`.
- **Result:** `fow.validate` passed (**893,803 parameters**, max `1.10e+08` FLOPs/move, 0.0% of budget). Beat `agents/rl-v1` **100.0 / 100** (`--seed 21`). Scored **90.0 / 100** (**1606 Elo [1500, 1734]**) on a 100-game eval vs `bot:guess-sf-16x1000` (`--seed 20`). Re-evaluated on a 200-game benchmark to tighten the confidence interval, achieving **175.0 / 200 (87.5%)** (**1563 Elo [1482, 1637]**).

| Checkpoint | Method | vs. `bot:guess-sf-16x1000` | Arena Elo (95% CI) | Params |
| :--- | :--- | ---: | ---: | ---: |
| `agents/dagger-v2` | Supervised DAgger v2 (913K pos) | 79.0 / 100 (79.0%) | 1455 [1389, 1526] | 893,803 |
| `agents/rl-v1` | KL-PPO (30 iters × 64 games) | 83.0 / 100 (83.0%) | 1500 [1416, 1587] | 893,803 |
| `agents/rl-v2` | Moving-magnet KL-PPO (100-game eval) | 90.0 / 100 (90.0%) | 1606 [1500, 1734] | 893,803 |
| **`agents/rl-v2-1563`** | **Moving-magnet KL-PPO (200-game eval)** | **175.0 / 200 (87.5%)** | **1563 [1482, 1637]** | **893,803** |

- **Decision:** lock in `submission/` and freeze as `agents/rl-v2-1563` (**1563 Elo** on 200 games, **+108 Elo** over DAgger v2, <1M parameter bonus intact). Adopt 200-game benchmarks (`--games 200`) going forward to reduce Elo variance.

---

#### Part C: Inference-Time Information-Gain Tie-Breaker Ablation
- **Question / hypothesis:** adding a zero-parameter inference-time information-gain tie-breaker ($s(a) = \pi_{\text{prior}}(a \mid o_t) + \lambda I(a)$, $\lambda = 0.03$) over the top-5 policy candidates in `submission/agent.py` should improve fog-clearing decisions without hurting tactics.
- **Setup:** modified `submission/agent.py` to score top-5 moves by softmax probability plus normalized newly revealed hidden squares when the top-2 probability margin was `< 0.15`. Validated determinism (`fow.validate` passed; 893,803 params; 0.0% FLOPs) and evaluated 100 games vs `bot:guess-sf-16x1000` (`--seed 20`).
- **Result:** win rate dropped to **81.0 / 100** (**1476 Elo [1398, 1570]**).
- **Decision:** hand-crafted scouting bonuses without lookahead search nudged pieces into unsafe squares and overrode the RL policy's learned safety. Reverted `submission/agent.py` to pure `argmax` policy + visible king-capture override.

### 2026-12-01: Gated Belief-Conditioned Policy and Iterative WARP RL

### Architecture Upgrade (Option 3: Gated Belief Fusion)
- **Motivation:** Pure trunk scaling plateaued under the 1M parameter budget. To exploit hidden-state predictions directly in move selection without blowing the parameter cap, we added a learned gated belief-fusion module (`belief_proj` + `belief_gate`, +45,408 params) on top of the 893,803-param SE-ResNet trunk (`channels=96, blocks=5`), bringing the total to **939,211 parameters** (~1.01e+08 mean FLOPs/move, 0.0% of the 1e+12 budget).
- **Zero-Init Transfer (Stage A):** Transferred all 893,803 weights from `agents/rl-soup-1563` and zero-initialized the final `belief_proj` layer so the policy starts identically at 1563 Elo (`agents/belief-init`).

### Stage B: Distillation & Belief Re-alignment
- Trained for 4 epochs on `data/dagger_all` (867,884 train / 45,678 val positions) with differential learning rates (`lr_new=3e-4`, `lr_trunk=5e-5`), KL distillation against `agents/rl-soup-1563`, and auxiliary value/belief supervision (`agents/belief-distilled`).
- **Result:** `tr_kl=0.0104`, `tr_belief=0.1748`, `val_loss=0.1844`, **91.1% teacher agreement**.

### Stage C & D: Iterative RL + WARP Weight Averaging
All RL rounds used PPO with `--shape-coef 0.015`, `--kl-coef 0.06`, `--kl-refresh 40`, and 128 games/iter:

| Checkpoint | Method / Recipe | Benchmark (`bot:guess-sf-16x1000`) | Win Score | Elo (95% CI) |
| :--- | :--- | :--- | :--- | :--- |
| `agents/rl-soup-1563` | 894K baseline soup | 200 games (seed 20) | 175.0 / 200 | 1563 |
| `agents/belief-rl-1579` | RL Round 1 (`belief-distilled`, 150 iters, `lr=3e-5`, seed 500) | 200 games (seed 20) | 177.0 / 200 | **1579** `[1513, 1674]` |
| `rl1 + best` soup | 50/50 soup of `belief-rl-1579` + `belief-rl-best` (different KL basins) | 200 games (seed 20) | 167.0 / 200 | 1506 `[1460, 1579]` (reverted) |
| `agents/belief-rl2-1588` | RL Round 2 (`belief-rl-1579`, 120 iters, `lr=2e-5`, seed 600) | 200 games (seed 20) | 178.0 / 200 | **1588** `[1500, 1674]` |
| `agents/belief-soup-1606` | Same-basin 50/50 WARP soup (`1579` + `1588`) | 200 games (seed 20) | 180.0 / 200 | **1606** `[1540, 1687]` |
| `agents/belief-soup-1606` | Fresh-seed confirmation | 400 games (seed 99) | 356.0 / 400 | **1588** `[1533, 1649]` |
| `agents/belief-rl3-1681` | **Iterative WARP Round 3** (`belief-soup-1606`, 100 iters, `lr=1.5e-5`, seed 700) | 400 games (seed 99) | **373.0 / 400** | **1681** `[1632, 1745]` |
| `soup-1606 + rl3` soup | 50/50 soup of `belief-soup-1606` + `belief-rl3-1681` | 400 games (seed 99) | 354.0 / 400 | 1579 `[1533, 1643]` (reverted) |

### Key Takeaways & Final Freeze
- **Gated belief fusion + iterative WARP** lifted performance by **+118 Elo** over the 894K champion (`1563 -> 1681 Elo`, 93.25% win rate over 400 games on seed 99).
- Same-basin weight averaging (`1579 + 1588 -> 1606`) created a stronger initialization for Round 3, which then jumped +93 Elo on the 400-game benchmark; averaging across distant basins (`rl1 + early best` or `1606 + 1681`) degraded performance and was reverted.
- **Frozen tournament submission:** `submission/` locked to `agents/belief-rl3-1681` (939,211 params, validated `VALID`).


### 2026-12-01: Final Polish - Iterative WARP Round 4 (1681 -> 1688 Elo)
- **RL Round 4 (`agents/belief-rl4-1688`):** Initialized from `agents/belief-rl3-1681`, trained for 100 iters (`lr=1e-5 -> 1e-6`, `--shape-coef 0.015`, `--kl-coef 0.06`, `--kl-refresh 40`, seed 800).
  - **400-game benchmark (seed 99):** **374.0 / 400 (93.5% win rate)**, **1688 Elo** `[1627, 1755]`.
- **50/50 Soup (`1681` + `1688`):** Scored 368.0 / 400 (**1649 Elo** `[1588, 1710]`); reverted in favor of `belief-rl4-1688`.
- **Final Frozen Submission (Dec 4 Freeze):** `submission/` locked to `agents/belief-rl4-1688` (939,211 params, validated `VALID`).