"""Multi-task SE-ResNet policy agent with 27-plane features and king-capture override."""
import json
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import encode, legal_indices  # noqa: E402
from model import PolicyNet  # noqa: E402
from fow.memory import Memory  # noqa: E402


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

    @torch.no_grad()
    def act(self, obs: dict) -> str:
        self.memory.update(obs)
        for move in obs["legal_moves"]:
            if obs["enemy"].get(move[2:4]) == "K":
                return move
        x = torch.from_numpy(
            encode(obs, self.memory.last_seen, self.memory.remaining())
        ).unsqueeze(0).to(self.device)
        logits = self.net(x)[0].cpu()
        legal = legal_indices(obs)
        best = max(legal, key=lambda i: logits[i].item())
        return legal[best]