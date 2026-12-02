"""Multi-task SE-ResNet with Gated Belief-Conditioned Policy Fusion."""
import torch
import torch.nn as nn


class SEBlock(nn.Module):
    def __init__(self, c: int, reduction: int = 4):
        super().__init__()
        mid = max(8, c // reduction)
        self.fc = nn.Sequential(
            nn.Linear(c, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, c),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.fc(x.mean(dim=(2, 3))).view(b, c, 1, 1)
        return x * w


class Block(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)
        self.se = SEBlock(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.b1(self.c1(x)))
        y = self.se(self.b2(self.c2(y)))
        return torch.relu(x + y)


class PolicyNet(nn.Module):
    def __init__(self, in_planes: int = 27, channels: int = 96, blocks: int = 5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.head = nn.Conv2d(channels, 64, 1)
        self.value_head = nn.Sequential(
            nn.Linear(channels, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Tanh(),
        )
        self.belief_head = nn.Conv2d(channels, 7, 1)  # 0=none, 1..6=PNBRQK

        # Gated Belief Fusion (zero-init output so H' = H at step 0)
        self.belief_proj = nn.Sequential(
            nn.Conv2d(7, 48, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, channels, 3, padding=1),
        )
        self.belief_gate = nn.Conv2d(7, channels, 1)

        nn.init.zeros_(self.belief_proj[-1].weight)
        nn.init.zeros_(self.belief_proj[-1].bias)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        feat = self.blocks(self.stem(x))
        b_logits = self.belief_head(feat)              # [B, 7, 8, 8]
        b_probs = torch.softmax(b_logits, dim=1)       # [B, 7, 8, 8]
        gate = torch.sigmoid(self.belief_gate(b_probs))
        fused = feat + gate * self.belief_proj(b_probs)

        p = self.head(fused).flatten(2).transpose(1, 2).reshape(x.shape[0], 64 * 64)
        if not return_aux:
            return p
        v = self.value_head(feat.mean(dim=(2, 3))).squeeze(-1)
        b = b_logits.flatten(2)                        # [B, 7, 64]
        return p, v, b