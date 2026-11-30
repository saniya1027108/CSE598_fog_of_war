"""RL-v2: Moving-Magnet KL-Anchored Self-Play PPO with Opponent Pool & Material Shaping."""
import argparse
import copy
import json
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from fow.bots import make_bot
from fow.game import Game
from fow.memory import Memory

PIECE_VAL = {"P": 1.0, "N": 3.0, "B": 3.0, "R": 5.0, "Q": 9.0, "K": 0.0}

# Global worker state (initialized once per CPU worker)
_W_NET = None
_W_OPP_NET = None
_W_SF_FAST = None
_W_SF_STRONG = None
_W_ENCODE = None
_W_LEGAL = None


def _init_worker(agent_dir: str, cfg: dict):
    global _W_NET, _W_OPP_NET, _W_SF_FAST, _W_SF_STRONG, _W_ENCODE, _W_LEGAL
    torch.set_num_threads(1)
    if agent_dir not in sys.path:
        sys.path.insert(0, agent_dir)
    from features import encode, legal_indices
    from model import PolicyNet

    _W_ENCODE = encode
    _W_LEGAL = legal_indices

    _W_NET = PolicyNet(cfg["in_planes"], cfg["channels"], cfg["blocks"])
    _W_NET.eval()

    _W_OPP_NET = PolicyNet(cfg["in_planes"], cfg["channels"], cfg["blocks"])
    _W_OPP_NET.eval()

    _W_SF_FAST = make_bot("bot:guess-sf-4x500")
    _W_SF_STRONG = make_bot("bot:guess-sf-16x1000")


def _own_material(obs: dict) -> float:
    return sum(PIECE_VAL.get(p.upper(), 0.0) for p in obs["own"].values())


@torch.no_grad()
def _pick_policy_move(net, obs: dict, mem: Memory, rng: random.Random, sample: bool):
    """Run one forward pass; return (uci, state, mask, action_idx, logp, value)."""
    for mv in obs["legal_moves"]:
        if obs["enemy"].get(mv[2:4]) == "K":
            return mv, None, None, None, None, None

    x = _W_ENCODE(obs, mem.last_seen, mem.remaining())
    legal = _W_LEGAL(obs)
    idxs = list(legal.keys())

    mask = np.zeros(4096, dtype=np.bool_)
    mask[idxs] = True

    xt = torch.from_numpy(x).unsqueeze(0)
    logits, val, _ = net(xt, return_aux=True)
    logits = logits[0]
    v = float(val[0].item())

    legal_logits = logits[idxs]
    log_probs = F.log_softmax(legal_logits, dim=0)

    if sample:
        probs = log_probs.exp().numpy()
        pos = rng.choices(range(len(idxs)), weights=probs, k=1)[0]
    else:
        pos = int(torch.argmax(legal_logits).item())

    act_idx = idxs[pos]
    logp = float(log_probs[pos].item())
    return legal[act_idx], x, mask, act_idx, logp, v


def _play_one_game(args):
    """Play one rollout game and return (transitions, outcome, opp_type)."""
    state_dict, opp_state_dict, seed, opp_type, gamma, lam, shape_coef = args
    _W_NET.load_state_dict(state_dict)
    if opp_state_dict is not None:
        _W_OPP_NET.load_state_dict(opp_state_dict)

    rng = random.Random(seed)
    my_color = "white" if (seed % 2 == 0) else "black"
    opp_color = "black" if my_color == "white" else "white"

    g = Game()
    my_mem = Memory()
    opp_mem = Memory()

    if opp_type == "sf_fast":
        _W_SF_FAST.reset(opp_color, seed + 100000)
    elif opp_type == "sf_strong":
        _W_SF_STRONG.reset(opp_color, seed + 200000)

    traj = []  # list of (x, mask, act_idx, logp, val, step_r)
    prev_own_mat = None

    while not g.over:
        turn = g.turn
        obs = g.observation()
        if turn == my_color:
            my_mem.update(obs)
            cur_own_mat = _own_material(obs)

            # Credit loss/promotion of our own pieces since our previous turn
            if prev_own_mat is not None and len(traj) > 0 and shape_coef > 0.0:
                delta_own = cur_own_mat - prev_own_mat
                if delta_own != 0.0:
                    prev = traj[-1]
                    r_upd = float(np.clip(prev[5] + shape_coef * delta_own, -0.15, 0.15))
                    traj[-1] = (prev[0], prev[1], prev[2], prev[3], prev[4], r_upd)
            prev_own_mat = cur_own_mat

            mv, x, mask, act_idx, logp, v = _pick_policy_move(
                _W_NET, obs, my_mem, rng, sample=True
            )

            # Credit immediate visible enemy capture
            cap_piece = obs["enemy"].get(mv[2:4])
            step_r = 0.0
            if cap_piece and shape_coef > 0.0:
                step_r = float(np.clip(shape_coef * PIECE_VAL.get(cap_piece.upper(), 0.0), -0.15, 0.15))

            if x is not None:
                traj.append((x, mask, act_idx, logp, v, step_r))
            g.play(mv)
        else:
            if opp_type == "sf_fast":
                mv = _W_SF_FAST.act(obs)
            elif opp_type == "sf_strong":
                mv = _W_SF_STRONG.act(obs)
            elif opp_type == "pool":
                opp_mem.update(obs)
                mv, *_ = _pick_policy_move(_W_OPP_NET, obs, opp_mem, rng, sample=True)
            else:  # self-play
                opp_mem.update(obs)
                mv, *_ = _pick_policy_move(_W_NET, obs, opp_mem, rng, sample=True)
            g.play(mv)

    score = g.score(my_color)
    terminal_reward = 2.0 * score - 1.0

    T = len(traj)
    if T == 0:
        return [], score, opp_type

    vals = [t[4] for t in traj]
    step_rs = [t[5] for t in traj]
    advs = np.zeros(T, dtype=np.float32)
    rets = np.zeros(T, dtype=np.float32)

    gae = 0.0
    for t in reversed(range(T)):
        next_val = 0.0 if t == T - 1 else vals[t + 1]
        r_t = step_rs[t] + (terminal_reward if t == T - 1 else 0.0)
        delta = r_t + gamma * next_val - vals[t]
        gae = delta + gamma * lam * gae
        advs[t] = gae
        rets[t] = gae + vals[t]

    transitions = [
        (traj[t][0], traj[t][1], traj[t][2], traj[t][3], float(advs[t]), float(rets[t]))
        for t in range(T)
    ]
    return transitions, score, opp_type


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-dir", default="agents/rl-v1")
    ap.add_argument("--out-dir", default="submission")
    ap.add_argument("--best-out", default="agents/rl-v2-best.safetensors")
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--games-per-iter", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl-coef", type=float, default=0.06)
    ap.add_argument("--kl-refresh", type=int, default=40, help="Refresh KL magnet every N iters")
    ap.add_argument("--pool-interval", type=int, default=20, help="Add snapshot to pool every N iters")
    ap.add_argument("--pool-size", type=int, default=5)
    ap.add_argument("--shape-coef", type=float, default=0.015, help="Material shaping weight")
    ap.add_argument("--ent-coef", type=float, default=0.004)
    ap.add_argument("--val-coef", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"RL-v2 on {device} | init={args.init_dir} -> out={args.out_dir}", flush=True)

    sys.path.insert(0, args.init_dir)
    from model import PolicyNet

    cfg = json.load(open(os.path.join(args.init_dir, "config.json")))
    init_weights = load_file(os.path.join(args.init_dir, "weights", "model.safetensors"))

    net = PolicyNet(cfg["in_planes"], cfg["channels"], cfg["blocks"]).to(device)
    net.load_state_dict(init_weights)

    ref_net = copy.deepcopy(net).to(device).eval()
    for p in ref_net.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.min_lr)
    rng = random.Random(args.seed)

    # Rolling opponent pool starts with the initial frozen checkpoint
    pool_states = [{k: v.cpu().clone() for k, v in net.state_dict().items()}]
    best_strong_wr = -1.0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(args.init_dir, cfg),
    ) as pool:
        for it in range(1, args.iters + 1):
            t0 = time.time()
            cpu_state = {k: v.cpu() for k, v in net.state_dict().items()}

            # Mix: 35% rolling pool, 25% self-play, 20% sf_fast, 20% sf_strong
            jobs = []
            for g_idx in range(args.games_per_iter):
                r = g_idx % 20
                if r < 7:
                    opp = "pool"
                    opp_state = rng.choice(pool_states)
                elif r < 12:
                    opp = "self"
                    opp_state = None
                elif r < 16:
                    opp = "sf_fast"
                    opp_state = None
                else:
                    opp = "sf_strong"
                    opp_state = None
                g_seed = args.seed + it * 10000 + g_idx
                jobs.append((cpu_state, opp_state, g_seed, opp, args.gamma, args.lam, args.shape_coef))

            all_trans = []
            scores_by_opp = {"pool": [], "self": [], "sf_fast": [], "sf_strong": []}
            for trans, score, opp in pool.map(_play_one_game, jobs):
                all_trans.extend(trans)
                scores_by_opp[opp].append(score)

            t_roll = time.time() - t0
            n_steps = len(all_trans)

            xs = torch.from_numpy(np.stack([t[0] for t in all_trans]))
            masks = torch.from_numpy(np.stack([t[1] for t in all_trans]))
            acts = torch.tensor([t[2] for t in all_trans], dtype=torch.long)
            old_logps = torch.tensor([t[3] for t in all_trans], dtype=torch.float32)
            advs = torch.tensor([t[4] for t in all_trans], dtype=torch.float32)
            rets = torch.tensor([t[5] for t in all_trans], dtype=torch.float32)

            advs = (advs - advs.mean()) / (advs.std() + 1e-8)

            net.train()
            order = list(range(n_steps))
            tot_pi, tot_v, tot_kl, n_batches = 0.0, 0.0, 0.0, 0

            for _ in range(args.epochs):
                rng.shuffle(order)
                for start in range(0, n_steps, args.batch_size):
                    idx = order[start : start + args.batch_size]
                    bx = xs[idx].to(device)
                    bmask = masks[idx].to(device)
                    bact = acts[idx].to(device)
                    bold = old_logps[idx].to(device)
                    badv = advs[idx].to(device)
                    bret = rets[idx].to(device)

                    logits, v_pred, _ = net(bx, return_aux=True)
                    with torch.no_grad():
                        ref_logits = ref_net(bx, return_aux=False)

                    masked_logits = logits.masked_fill(~bmask, -1e9)
                    log_probs = F.log_softmax(masked_logits, dim=-1)
                    probs = log_probs.exp()
                    new_logp = log_probs.gather(1, bact.unsqueeze(1)).squeeze(1)

                    ref_log_probs = F.log_softmax(ref_logits.masked_fill(~bmask, -1e9), dim=-1)
                    kl = (probs * (log_probs - ref_log_probs)).sum(dim=-1).mean()
                    entropy = -(probs * log_probs).sum(dim=-1).mean()

                    ratio = (new_logp - bold).exp()
                    surr1 = ratio * badv
                    surr2 = torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip) * badv
                    pi_loss = -torch.min(surr1, surr2).mean()
                    v_loss = F.mse_loss(v_pred, bret)

                    loss = (
                        pi_loss
                        + args.val_coef * v_loss
                        - args.ent_coef * entropy
                        + args.kl_coef * kl
                    )

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()

                    tot_pi += pi_loss.item()
                    tot_v += v_loss.item()
                    tot_kl += kl.item()
                    n_batches += 1

            sched.step()
            cur_lr = sched.get_last_lr()[0]

            wr_pool = np.mean(scores_by_opp["pool"])
            wr_fast = np.mean(scores_by_opp["sf_fast"])
            wr_strong = np.mean(scores_by_opp["sf_strong"])
            print(
                f"iter {it:03d}/{args.iters} | steps={n_steps:5d} ({t_roll:.1f}s) | "
                f"pool={wr_pool:.3f} sf4={wr_fast:.3f} sf16={wr_strong:.3f} | "
                f"pi={tot_pi/n_batches:.4f} v={tot_v/n_batches:.4f} kl={tot_kl/n_batches:.4f} lr={cur_lr:.1e}",
                flush=True,
            )

            # Save latest weights into submission
            out_path = os.path.join(args.out_dir, "weights", "model.safetensors")
            latest_cpu = {k: v.cpu() for k, v in net.state_dict().items()}
            save_file(latest_cpu, out_path)

            if wr_strong >= best_strong_wr:
                best_strong_wr = wr_strong
                save_file(latest_cpu, args.best_out)

            # Add snapshot to rolling opponent pool
            if it % args.pool_interval == 0:
                pool_states.append({k: v.clone() for k, v in latest_cpu.items()})
                if len(pool_states) > args.pool_size:
                    pool_states.pop(0)
                print(f"  [pool] snapshot added (pool size={len(pool_states)})", flush=True)

            # Refresh KL magnet so the anchor moves forward with the policy
            if it % args.kl_refresh == 0 and it < args.iters:
                ref_net.load_state_dict(net.state_dict())
                print(f"  [kl] refreshed KL anchor at iter {it}", flush=True)

    print("RL-v2 fine-tuning complete.", flush=True)


if __name__ == "__main__":
    main()