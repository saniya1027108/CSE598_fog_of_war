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