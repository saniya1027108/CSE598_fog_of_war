"""Same network as the baseline, but it votes across boards that fit what it has seen.

Each move it keeps the real observation and draws a few hidden placements consistent
with visibility, captures, and pieces last seen. The network scores the legal moves
on every sample. The move with the most votes is played. A visible enemy king is
taken immediately. No engine calls.
"""
import json
import os
import random
import sys

import chess
import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import ORDER, encode, legal_indices, orient, sq_index  # noqa: E402
from model import PolicyNet  # noqa: E402
from fow.memory import Memory  # noqa: E402

SAMPLES = 8


def encode_seen(obs: dict, hidden: dict) -> np.ndarray:
    """Real observation, plus hypothesized enemy pieces treated as currently visible."""
    flat = encode(obs, {}).reshape(22, 64)
    color = obs["color"]
    for square, piece in hidden.items():
        index = orient(sq_index(square), color)
        flat[6 + ORDER.index(piece), index] = 1
        flat[12, index] = 1
    return flat.reshape(22, 8, 8)


class Agent:
    def __init__(self, agent_dir: str, device: str):
        cfg = json.load(open(os.path.join(agent_dir, "config.json")))
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.net = PolicyNet(cfg["in_planes"], cfg["channels"], cfg["blocks"])
        self.net.load_state_dict(load_file(os.path.join(agent_dir, "weights", "model.safetensors")))
        self.net.to(self.device).eval()

    def reset(self, color: str, seed: int) -> None:
        self.memory = Memory()
        self.rng = random.Random(seed)

    def _hidden(self, obs: dict) -> dict[str, str] | None:
        """One placement of the enemy pieces that are not on a visible square."""
        visible = set(obs["visible"])
        occupied = set(obs["own"]) | set(obs["enemy"])
        remaining = self.memory.remaining()
        for piece in obs["enemy"].values():
            remaining[piece] -= 1
        types = ["K"] * max(0, remaining["K"])
        for piece in "QRBNP":
            types += [piece] * max(0, remaining[piece])
        for _ in range(30):
            hidden: dict[str, str] = {}
            used: set[str] = set()
            failed = False
            for piece in types:
                remembered = [
                    sq for sq, seen in self.memory.last_seen.items()
                    if seen == piece and sq not in visible and sq not in occupied and sq not in used
                ]
                if remembered and self.rng.random() < 0.7:
                    sq = self.rng.choice(remembered)
                else:
                    candidates = []
                    for square in chess.SQUARES:
                        name = chess.square_name(square)
                        if name in visible or name in occupied or name in used:
                            continue
                        if piece == "P" and name[1] in "18":
                            continue
                        candidates.append(name)
                    if not candidates:
                        failed = True
                        break
                    sq = self.rng.choice(candidates)
                hidden[sq] = piece
                used.add(sq)
            if not failed:
                return hidden
        return None

    @torch.no_grad()
    def act(self, obs: dict) -> str:
        self.memory.update(obs)
        for move in obs["legal_moves"]:
            if obs["enemy"].get(move[2:4]) == "K":
                return move
        legal = legal_indices(obs)
        planes = [encode(obs, self.memory.last_seen)]
        for _ in range(SAMPLES):
            hidden = self._hidden(obs)
            if hidden is not None:
                planes.append(encode_seen(obs, hidden))
        batch = torch.from_numpy(np.stack(planes)).float().to(self.device)
        logits = self.net(batch).cpu()
        votes: dict[str, int] = {}
        mass: dict[str, float] = {}
        for row in logits:
            index = max(legal, key=lambda i: row[i].item())
            move = legal[index]
            votes[move] = votes.get(move, 0) + 1
            for index, move in legal.items():
                mass[move] = mass.get(move, 0.0) + float(row[index])
        return max(votes, key=lambda move: (votes[move], mass[move]))
