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
