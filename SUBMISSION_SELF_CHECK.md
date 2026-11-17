# Submission self-check for a student's coding agent

Draft for instructor review. This guide collects the project requirements and the CPU/GPU device-selection policy in the [submission announcement](ANNOUNCEMENT_DRAFT.md).

## Task and sources

You are the coding assistant helping a student audit their Fog-of-War Chess entry. The submitted chess-playing `Agent` is the student's model wrapper; you are the coding agent checking that wrapper and its supporting files.

Inspect the student's actual implementation, run the available checks, and return an evidence-based report. Preserve their model architecture, trained weights, and training/evaluation harness while adapting the submission interface. Fix routine compatibility problems in the student's submission when authorized to make fixes. Keep changes to the official referee, validator, limits, and game rules out of submission fixes.

Read these sources before auditing:

| Source | Purpose |
|---|---|
| [API.md](API.md) and [fow/api.py](../fow/api.py) | Interface, observations, process lifecycle, runtime |
| [COMPETITION.md](COMPETITION.md) | Limits, weights, releases, tournament entry selection |
| [POLICIES.md](POLICIES.md) | Permitted inference, data, reproduction, AI disclosure |
| [GRADING.md](GRADING.md) | Required project deliverables |
| [RULES.md](RULES.md) and [fow/game.py](../fow/game.py) | Game rules; the official implementation decides games |
| [fow/validate.py](../fow/validate.py), [fow/limits.py](../fow/limits.py), [fow/host.py](../fow/host.py), [fow/referee.py](../fow/referee.py) | What the automated tools actually enforce |

Apply the device-selection policy in the current submission announcement: each entry chooses `cpu` or `cuda`, records it in `submission/MODEL.md`, and is validated and played on that device. CPU-only entries are allowed; CUDA support and CUDA validation are not required for them. This policy supersedes the original template wording that assumes CUDA tournament inference. Apply any later instructor announcements as well. Report other unresolved disagreements, and record missing runtime information rather than inventing package versions or limits.

## 1. Audit the entry point and lifecycle

The required interface is:

```python
class Agent:
    def __init__(self, agent_dir: str, device: str) -> None: ...
    def reset(self, color: str, seed: int) -> None: ...
    def act(self, obs: dict) -> str: ...
```

- Verify that `submission/agent.py` imports without starting training, launching a game loop, or requesting interactive input.
- Load weights/configuration relative to `agent_dir`; eliminate dependencies on a particular working directory, home directory, or training checkpoint outside the submission.
- Require a declaration in `submission/MODEL.md` in the form `- **Tournament device:** cpu` or `- **Tournament device:** cuda`. Freeze the choice with the entry release, and use it for the acceptance checks.
- Respect the supplied PyTorch device and put model inputs on the appropriate device. Support the entry's declared device; support for the other device is optional. Do not silently switch devices or require CUDA initialization for a CPU-only entry.
- Use inference mode appropriately, including `model.eval()` and disabling gradient recording where suitable.
- Support both White and Black. The API's board coordinates are fixed, with White starting on ranks 1-2; reverse any internal orientation changes when decoding moves.
- Return one Python string contained in `obs["legal_moves"]`. Do not return a tensor, move object, dictionary, or `(move, score)` pair. Account for promotion suffixes and the API's castling notation.
- Clear game-specific memory, recurrent state, search trees, beliefs, and random-generator state in `reset`. Initialize every randomness source actually used from the supplied seed.
- Check repeated games in one process and fresh process starts. Identical seeds and observation sequences must reproduce the same moves on the target runtime.

The host loads `agent.py` as a standalone module and adds the submission directory to its import path. Check imports accordingly; a package-relative import such as `from .model import PolicyNet` in `agent.py` can fail. The supplied baseline demonstrates compatible imports.

The official referee supplies observations and legal moves. Hidden-board guesses may use the current observation and this game's permitted history; they must not access the referee's true board, the opponent's internals, or previous games. Read every observation field's semantics in `API.md`, especially `enemy`, `visible`, `last_move`, and `lost_on`.

## 2. Audit packaging and parameters

An example layout is:

```text
submission/
  agent.py
  model.py
  features.py
  config.json
  MODEL.md
  weights/
    model.safetensors
```

- Include all required inference helpers, configuration, and network weights. Helpers supplied by the official `fow` package may be imported from that package.
- Store every inference network's weights as `.safetensors` inside `submission/`. The rules prohibit other stored weight/data formats such as `.pt`, `.pth`, `.pkl`, `.npy`, and `.onnx`.
- Keep all non-weight submission files within the **5 MB** allowance (`5 * 1024 * 1024` bytes in `fow/limits.py`). Keep audit reports and game logs outside `submission/`.
- Count every element of every tensor in every submitted `.safetensors` file, including buffers. Sum ensembles, policy, value, and belief networks; quantization does not reduce this count.
- Follow the published requirement of **fewer than 250,000,000 parameters**. The current validator rejects only counts greater than that value, so exactly 250,000,000 can pass the tool while violating the written rule.
- Check that actual files, rather than unresolved large-file pointers or missing release assets, are present.

Run:

```bash
python -m fow.params submission
```

Record the measured total and each weight file's SHA-256 checksum. Compare them with `submission/MODEL.md`; the validator does not perform that comparison.

## 3. Audit FLOPs and resource limits

| Requirement | Limit or rule |
|---|---|
| Counted compute | At most **1,000,000,000,000 FLOPs per call to `act`** |
| Move wall clock | At most **10 seconds** on the official tournament machine |
| Agent loading | At most **300 seconds** |
| Tournament device | Entry declares **`cpu` or `cuda`** in `submission/MODEL.md` |
| CPU resources | Official CPU hardware and per-agent CPU resource allowance will be announced |
| Tournament GPU for CUDA entries | **NVIDIA RTX PRO 6000 Blackwell, 96 GB total VRAM** |
| GPU memory for CUDA entries | Use the instructor-announced allowance; it is unspecified in the current template |
| Network execution | PyTorch operations in the thread that calls `act` |

Both device choices have the same FLOP, move-time, and loading limits. CPU entries run on the tournament CPU; they do not need GPU validation. Record CPU thread settings and check them against the per-agent CPU resource allowance once announced. Do not assume exclusive access to all CPU cores or host memory.

For CUDA entries, the instructor has identified the tournament GPU as an NVIDIA RTX PRO 6000 Blackwell. NVIDIA lists [96 GB of memory for the RTX PRO 6000 Blackwell family](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000-family/). This is total hardware capacity; each CUDA submission's memory allowance remains to be announced. Competing agents share GPU resources, so do not assume your agent can reserve the whole card.

The host wraps `act` in `torch.utils.flop_counter.FlopCounterMode`. The budget covers the complete call: all network evaluations used in search, sampling, rollouts, candidate scoring, ensembles, and belief updates. A single-forward-pass estimate does not establish the total move cost.

- Trace every inference path and the maximum configured number of network evaluations per move. Check all models and batches used by that path.
- Use the host's measured FLOPs as evidence. The current validator also fails weighted models when every sampled move has zero counted FLOPs.
- Check the largest supported search/sampling workload and representative later-game positions, including promotion and castling paths where reachable. Average FLOPs below the cap do not establish that every move fits.
- Keep the student's algorithm within a defensible per-move bound, with headroom for data-dependent work. Record which branches and positions were actually exercised.
- Network computation in NumPy, other frameworks, custom kernels, background threads, or child processes is prohibited by the published inference policy. Moving work outside the counter is not a compatibility fix.
- Keep per-game neural decision computation in `act`; `reset` is for clearing state and initializing randomness.
- For CUDA entries, evaluate GPU memory using the complete agent, including loaded networks, activations, caches, and search state, once the official allowance is known.
- For CUDA entries, run actual model inference on the target Blackwell GPU with the official PyTorch/CUDA environment. A successful import or `torch.cuda.is_available()` check alone does not exercise the model's GPU operations. Record other GPU workloads when profiling; occupied memory and contention affect the result.

FLOP measurements and latency are different checks. Measure latency on the declared device. Local CPU or GPU timings do not certify the 10-second limit on different tournament hardware. Staff acceptance uses the entry's declared device and announced resources. Mark GPU-specific checks `NOT APPLICABLE` for CPU-only entries.

## 4. Run compatibility checks

Use a clean checkout with the release's exact code and weight files assembled as documented. Run commands from the repository root in the intended environment. Record the commit SHA, Python and package versions, device, hardware, commands, exit codes, and relevant output.

For an entry that declares **CPU inference**:

```bash
python -m fow.validate submission --device cpu --games 10
python -m fow.arena submission bot:random bot:greedy \
  --games 4 --device cpu --workers 1 --official \
  --out selfcheck-cpu-games.jsonl --log-dir selfcheck-cpu-logs
```

For an entry that declares **CUDA inference**:

```bash
python -m fow.validate submission --device cuda --games 10
python -m fow.arena submission bot:random bot:greedy \
  --games 4 --device cuda --workers 1 --official \
  --out selfcheck-cuda-games.jsonl --log-dir selfcheck-cuda-logs
```

Run the command pair matching the entry's declared device; checking the other device is optional. Each arena example runs four games per opponent, two in each color. It uses reference bots that do not need Stockfish. Use a fresh output filename for each run: the arena overwrites its output file.

If a CUDA entry currently has only CPU access, CPU-compatible code may be checked there for diagnostics, but report the required CUDA checks as `NOT RUN`. For a CPU entry, missing GPU access is irrelevant to device acceptance; report GPU-specific checks as `NOT APPLICABLE`.

Inspect the saved game records and agent logs, not just the process exit code or number of wins. Ordinary wins, losses, and draws are acceptable for compatibility. Agent exceptions, failed resets, crashes, illegal moves, and resource-limit forfeits require attention.

The default validator:

- Checks required file existence, listed forbidden extensions, non-weight size, and stored tensor counts.
- Loads the agent, plays ten games against a random bot with alternating colors, and enforces counted FLOPs.
- Replays the first two games in the same agent process and compares move sequences.
- Reports measured FLOPs and load/move timings.

Account for these current limitations:

- It does **not** set a move-time guard, so a hanging `act` can stall validation. Monitor execution; if needed, use a recorded external watchdog and classify an interrupted run as incomplete.
- Its game-failure detection can miss a failed `reset`. Inspect termination records separately.
- Its replay check does not test reproducibility across fresh process starts or all possible positions. Exercise fresh starts separately.
- It checks that `MODEL.md` exists, but does not verify its contents, weight checksums, training replication, or every policy requirement.
- It does not enforce the GPU-memory allowance or network/filesystem isolation.
- Passing sampled games does not prove a worst-case FLOP bound or compliance on all inference branches.

Do not change the official tools or raise their limits to obtain a passing result. Record tool defects separately from submission defects.

## 5. Audit inference policy and dependencies

- Confirm that move/position judgments come from the student's trained or fine-tuned neural networks, as required by `POLICIES.md`.
- Inspect inference paths for prohibited engines, hand-written evaluations or move preferences, opening books, lookup tables, non-neural learned components, and stored game statistics. Training-time engine use is governed separately by the published policies.
- Confirm that runtime code uses only the permitted observation and current-game memory.
- Confirm that inference performs no network requests, writes no files, and accesses no application data outside `submission/`. Standard imports from the provided runtime are expected.
- Verify that dependencies fit the documented environment: Linux, Python 3.11, PyTorch, NumPy, safetensors, python-chess, and official `fow`. Vendor permitted pure-Python helpers within the size limit. Follow the existing Canvas approval requirement for compiled extensions.
- Do not download models, install dependencies, or regenerate weights during `__init__`, `reset`, or `act`.

Exact runtime package versions, CPU hardware and resource allowances, and the GPU memory allowance are still pending. Record checks that depend on those announcements as `NEEDS STAFF INFORMATION` until they can be completed. The GPU allowance applies only to CUDA entries. Static code review alone does not verify every policy restriction.

## 6. Audit documentation, reproduction, and release

- Complete `submission/MODEL.md`: declared tournament device (`cpu` or `cuda`), architecture, all counted networks, measured parameters, relative weight paths, SHA-256 checksums, data sources, training compute, and reproduction command.
- Check `REPRODUCE.md` and `reproduce.sh` against the actual pipeline. Required code/configuration must be committed; external data or pretrained weights used by the pipeline must be publicly downloadable as permitted by the policies.
- Check that reproduction covers data generation/download, each training stage, seeds, exact environment, assembly of `submission/`, hardware, time, and expected results. Resolve references to private local paths or manual steps.
- Run the reproduction workflow from a fresh checkout when the necessary compute is available. Record whether it was actually run. Reviewing the script does not establish successful reproduction.
- The published replication requirement is a valid model within 100 Elo of the entry, assessed using at least 200 head-to-head games, with the pipeline taking hours rather than days. Do not claim that threshold was met without the corresponding run and measurement.
- Keep `JOURNAL.md`, `AI_USE.md`, and pushed experiment history consistent with the work. Follow the published AI-disclosure and commit-attribution requirements; the student's hypotheses and decisions remain their journal work.
- Keep the repository private and provide access to `cse598topicsintrodlasu-bz` as requested in the submission announcement. Preserve existing required staff access.
- Check the `entry-` release procedure in `COMPETITION.md`. Larger weights must be accessible as release assets with unambiguous destination paths inside `submission/`. The release must contain the intended code and weights by the relevant deadline.
- If repository access, remote releases, or deadlines cannot be checked with available tools, identify those checks as unverified rather than assuming they are satisfied.

## 7. Return an audit report

Return a concise report, optionally saved as `SELF_CHECK_REPORT.md` at the repository root, with a row for each check:

| Check | Status | Evidence or remaining work |
|---|---|---|
| Declared tournament device | PASS / FAIL | Exact `MODEL.md` declaration and matching validation device |
| API, both colors, reset, and fresh starts | PASS / FAIL / NOT RUN | Files reviewed and cases actually exercised |
| Required files, allowed formats, and non-weight size | PASS / FAIL / NOT RUN | Measured bytes and validation output |
| Parameter count and weight checksums | PASS / FAIL / NOT RUN | Total, file list, and checksum comparison |
| Counted FLOPs and maximum-workload review | PASS / FAIL / NOT RUN | Measured maximum, configured workload bound, coverage gaps |
| Official move-time and load limits | PASS / FAIL / NOT RUN | Target hardware and observed maxima |
| Exact runtime and CPU resource allowance | PASS / FAIL / NOT RUN / NEEDS STAFF INFORMATION | Runtime identity, official CPU hardware and resource settings |
| GPU validation and memory for CUDA entries | PASS / FAIL / NOT RUN / NOT APPLICABLE / NEEDS STAFF INFORMATION | Declared device, memory measurement, announced allowance; not applicable to CPU-only entries |
| Seeded replay and state isolation | PASS / FAIL / NOT RUN | Replayed cases and fresh-process checks |
| Inference-policy and dependency review | PASS / FAIL / NOT RUN / NEEDS STAFF INFORMATION | Inspected paths and limits of the review |
| Model card and reproduction documentation | PASS / FAIL / NOT RUN | Artifacts and discrepancies |
| Full reproduction and strength comparison | PASS / FAIL / NOT RUN | Pipeline timing, match size, measured result |
| Repository access, release, and AI disclosure | PASS / FAIL / NOT RUN | Verified metadata or missing access |

Distinguish measured results from estimates and static review. Include changed files, reasons for fixes, commands actually run, failures, and remaining work. A `VALID` validator result alone is not an overall certification. Report incomplete checks explicitly, and leave grading and policy decisions to course staff.
