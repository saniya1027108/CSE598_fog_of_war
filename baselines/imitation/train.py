"""Train the multi-task Policy+Value+Belief network and save the best validation checkpoint."""
import argparse
import copy
import glob
import importlib.util
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file


def load_model_class(agent_dir):
    spec = importlib.util.spec_from_file_location("agent_model", os.path.join(agent_dir, "model.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.PolicyNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dagger_v1")
    ap.add_argument("--agent-dir", default="submission")
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--val-weight", type=float, default=0.5)
    ap.add_argument("--belief-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    shards = sorted(glob.glob(os.path.join(args.data, "*.npz")))
    data = [np.load(s) for s in shards]
    x = np.concatenate([d["x"] for d in data])
    y = np.concatenate([d["y"] for d in data]).astype(np.int64)
    legal = np.concatenate([d["legal"] for d in data])
    has_aux = "v" in data[0] and "b" in data[0]
    v = np.concatenate([d["v"] for d in data]).astype(np.float32) if has_aux else None
    b = np.concatenate([d["b"] for d in data]).astype(np.int64) if has_aux else None

    n = len(y)
    perm = np.random.permutation(n)
    n_val = max(1, int(args.val * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    print(f"{n} positions from {len(shards)} shards (aux={has_aux}); {len(tr_idx)} train / {n_val} val")

    dev = torch.device(args.device)
    in_planes = x.shape[1]
    net = load_model_class(args.agent_dir)(in_planes, args.channels, args.blocks).to(dev)
    print(f"model: {sum(p.numel() for p in net.parameters()):,} parameters")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(tr_idx) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    def batch(idx):
        xb = torch.from_numpy(x[idx]).float().to(dev)
        yb = torch.from_numpy(y[idx]).to(dev)
        mb = torch.from_numpy(np.unpackbits(legal[idx], axis=1)).bool().to(dev)
        vb = torch.from_numpy(v[idx]).to(dev) if has_aux else None
        bb = torch.from_numpy(b[idx]).to(dev) if has_aux else None
        return xb, yb, mb, vb, bb

    best_acc = -1.0
    best_state = None

    for ep in range(args.epochs):
        net.train()
        t = time.time()
        np.random.shuffle(tr_idx)
        tot = 0.0
        for i in range(0, len(tr_idx), args.batch):
            xb, yb, mb, vb, bb = batch(tr_idx[i:i + args.batch])
            if has_aux:
                p_out, v_out, b_out = net(xb, return_aux=True)
                loss = (
                    F.cross_entropy(p_out.masked_fill(~mb, -1e9), yb)
                    + args.val_weight * F.mse_loss(v_out, vb)
                    + args.belief_weight * F.cross_entropy(b_out, bb)
                )
            else:
                p_out = net(xb)
                loss = F.cross_entropy(p_out.masked_fill(~mb, -1e9), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(yb)

        net.eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, n_val, 1024):
                xb, yb, mb, _, _ = batch(val_idx[i:i + 1024])
                logits = net(xb).masked_fill(~mb, -1e9)
                correct += (logits.argmax(1) == yb).sum().item()
        acc = correct / n_val
        marker = ""
        if acc > best_acc:
            best_acc = acc
            best_state = copy.deepcopy(net.state_dict())
            marker = " *best*"
        print(f"epoch {ep + 1}: train loss {tot / len(tr_idx):.3f}, val match {acc:.3f} ({time.time() - t:.0f}s){marker}", flush=True)

    os.makedirs(os.path.join(args.agent_dir, "weights"), exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in best_state.items()},
              os.path.join(args.agent_dir, "weights", "model.safetensors"))
    json.dump({"in_planes": in_planes, "channels": args.channels, "blocks": args.blocks},
              open(os.path.join(args.agent_dir, "config.json"), "w"), indent=1)
    print(f"saved best checkpoint (val match {best_acc:.3f}) to {args.agent_dir}/weights/model.safetensors")


if __name__ == "__main__":
    main()