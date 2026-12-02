"""Stage B: Re-align belief_head and warm up Gated Belief Fusion via KL distillation."""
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
from safetensors.torch import load_file, save_file


def load_agent(agent_dir, dev):
    spec = importlib.util.spec_from_file_location(f"model_{os.path.basename(agent_dir)}", os.path.join(agent_dir, "model.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cfg = json.load(open(os.path.join(agent_dir, "config.json")))
    net = m.PolicyNet(**cfg).to(dev)
    net.load_state_dict(load_file(os.path.join(agent_dir, "weights", "model.safetensors")), strict=True)
    return net, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dagger_all")
    ap.add_argument("--student-dir", default="agents/belief-init")
    ap.add_argument("--teacher-dir", default="agents/rl-soup-1563")
    ap.add_argument("--out-dir", default="submission")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr-new", type=float, default=3e-4)
    ap.add_argument("--lr-trunk", type=float, default=5e-5)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.15)
    ap.add_argument("--val-weight", type=float, default=0.5)
    ap.add_argument("--belief-weight", type=float, default=1.0)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    shards = sorted(glob.glob(os.path.join(args.data, "*.npz")))
    data = [np.load(s) for s in shards]
    x = np.concatenate([d["x"] for d in data])
    y = np.concatenate([d["y"] for d in data]).astype(np.int64)
    legal = np.concatenate([d["legal"] for d in data])
    v = np.concatenate([d["v"] for d in data]).astype(np.float32)
    b = np.concatenate([d["b"] for d in data]).astype(np.int64)

    n = len(y)
    perm = np.random.permutation(n)
    n_val = max(1, int(args.val * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    print(f"Distill on {len(tr_idx)} train / {n_val} val positions")

    student, cfg = load_agent(args.student_dir, dev)
    teacher, _ = load_agent(args.teacher_dir, dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    new_params, trunk_params = [], []
    for name, p in student.named_parameters():
        if name.startswith(("belief_proj", "belief_gate", "belief_head")):
            new_params.append(p)
        else:
            trunk_params.append(p)

    opt = torch.optim.AdamW([
        {"params": new_params, "lr": args.lr_new},
        {"params": trunk_params, "lr": args.lr_trunk},
    ], weight_decay=1e-4)
    total_steps = args.epochs * math.ceil(len(tr_idx) / args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-6)

    def batch(idx):
        xb = torch.from_numpy(x[idx]).float().to(dev)
        yb = torch.from_numpy(y[idx]).to(dev)
        mb = torch.from_numpy(np.unpackbits(legal[idx], axis=1)).bool().to(dev)
        vb = torch.from_numpy(v[idx]).to(dev)
        bb = torch.from_numpy(b[idx]).to(dev)
        return xb, yb, mb, vb, bb

    best_val = float("inf")
    best_state = None

    for ep in range(args.epochs):
        student.train()
        t0 = time.time()
        np.random.shuffle(tr_idx)
        tot_kl = tot_b = 0.0
        for i in range(0, len(tr_idx), args.batch):
            xb, yb, mb, vb, bb = batch(tr_idx[i:i + args.batch])
            with torch.no_grad():
                t_logits = teacher(xb).masked_fill(~mb, -1e9)
                t_probs = F.softmax(t_logits, dim=-1)

            p_out, v_out, b_out = student(xb, return_aux=True)
            s_logp = F.log_softmax(p_out.masked_fill(~mb, -1e9), dim=-1)

            kl_loss = F.kl_div(s_logp, t_probs, reduction="batchmean")
            ce_loss = F.cross_entropy(p_out.masked_fill(~mb, -1e9), yb)
            v_loss = F.mse_loss(v_out, vb)
            b_loss = F.cross_entropy(b_out, bb)

            loss = (
                args.kl_weight * kl_loss
                + args.ce_weight * ce_loss
                + args.val_weight * v_loss
                + args.belief_weight * b_loss
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_kl += kl_loss.item() * len(yb)
            tot_b += b_loss.item() * len(yb)

        student.eval()
        val_loss = 0.0
        agree = 0
        with torch.no_grad():
            for i in range(0, n_val, 1024):
                xb, yb, mb, vb, bb = batch(val_idx[i:i + 1024])
                t_logits = teacher(xb).masked_fill(~mb, -1e9)
                t_probs = F.softmax(t_logits, dim=-1)
                p_out, v_out, b_out = student(xb, return_aux=True)
                s_logits = p_out.masked_fill(~mb, -1e9)
                s_logp = F.log_softmax(s_logits, dim=-1)
                kl = F.kl_div(s_logp, t_probs, reduction="batchmean")
                bl = F.cross_entropy(b_out, bb)
                val_loss += (kl.item() + bl.item()) * len(yb)
                agree += (s_logits.argmax(1) == t_logits.argmax(1)).sum().item()

        val_loss /= n_val
        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(student.state_dict())
            marker = " *best*"
        print(
            f"epoch {ep + 1}: tr_kl={tot_kl / len(tr_idx):.4f} tr_belief={tot_b / len(tr_idx):.4f} | "
            f"val_loss={val_loss:.4f} teacher_agree={agree / n_val:.3f} ({time.time() - t0:.0f}s){marker}",
            flush=True,
        )

    save_file(
        {k: v.detach().cpu().contiguous() for k, v in best_state.items()},
        os.path.join(args.out_dir, "weights", "model.safetensors"),
    )
    print(f"Saved distilled checkpoint to {args.out_dir}/weights/model.safetensors")


if __name__ == "__main__":
    main()