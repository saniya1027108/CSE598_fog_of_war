"""Generate multi-task DAgger + imitation data using submission/features.py.

Writes one .npz shard per worker with:
    x      float16 [N, 27, 8, 8]  input planes
    y      int16   [N]            teacher move index
    v      float32 [N]            Stockfish value in [-1, 1]
    b      uint8   [N, 64]        true enemy piece class per oriented square (0=none, 1..6=PNBRQK)
    legal  uint8   [N, 512]       packed bit mask of legal move indices
"""
import argparse
import importlib.util
import multiprocessing as mp
import os
import random
import sys

import chess
import chess.engine
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_fspec = importlib.util.spec_from_file_location("sub_features", os.path.join(ROOT, "submission", "features.py"))
_fmod = importlib.util.module_from_spec(_fspec)
_fspec.loader.exec_module(_fmod)
N_MOVES, encode, legal_indices, move_index, orient = (_fmod.N_MOVES, _fmod.encode, _fmod.legal_indices, _fmod.move_index, _fmod.orient)
from fow.bots import make_bot, stockfish_path  # noqa: E402
from fow.game import Game  # noqa: E402
from fow.memory import Memory  # noqa: E402

PIECE_CLASS = {
    chess.PAWN: 1, chess.KNIGHT: 2, chess.BISHOP: 3,
    chess.ROOK: 4, chess.QUEEN: 5, chess.KING: 6,
}


class NoisyAgent:
    """Wraps a neural agent with light opening exploration for diverse self-play."""
    def __init__(self, agent_dir: str, eps: float = 0.15, opening_plies: int = 10):
        spec = importlib.util.spec_from_file_location("sp_agent", os.path.join(agent_dir, "agent.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.agent = mod.Agent(agent_dir, "cpu")
        self.eps = eps
        self.opening_plies = opening_plies

    def reset(self, color: str, seed: int):
        self.agent.reset(color, seed)
        self.rng = random.Random(seed + 17)
        self.ply = 0

    def act(self, obs: dict) -> str:
        mv = self.agent.act(obs)
        if self.ply < self.opening_plies and self.rng.random() < self.eps:
            mv = self.rng.choice(obs["legal_moves"])
        self.ply += 1
        return mv

    def close(self):
        pass


def teacher_label(engine, game, nodes):
    for mv in game.legal_uci():
        if game.board.piece_type_at(chess.parse_square(mv[2:4])) == chess.KING:
            return mv, 1.0
    try:
        info = engine.analyse(game.board.copy(stack=False), chess.engine.Limit(nodes=nodes))
        pv = info.get("pv")
        if not pv:
            return None, 0.0
        mv = pv[0].uci()
        cp = info["score"].pov(game.board.turn).score(mate_score=10000)
        val = float(np.tanh(cp / 400.0))
    except Exception:
        return None, 0.0
    return (mv, val) if mv in game.legal_uci() else (None, 0.0)


def enemy_belief_target(board: chess.Board, color: str) -> np.ndarray:
    b = np.zeros(64, np.uint8)
    enemy_color = not board.turn
    for sq, piece in board.piece_map().items():
        if piece.color == enemy_color:
            b[orient(sq, color)] = PIECE_CLASS[piece.piece_type]
    return b


def worker(args):
    wid, n_games, nodes, keep, out, seed, selfplay_dir = args
    rng = random.Random(seed + wid)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path())
    engine.configure({"Threads": 1, "Hash": 16})

    matchups = [
        ("bot:guess-sf-4x500", "bot:guess-sf-4x500"),
        ("bot:guess-sf-4x500", "bot:greedy"),
    ]
    if selfplay_dir:
        matchups += [
            ("selfplay", "selfplay"),
            ("selfplay", "selfplay"),
            ("selfplay", "bot:guess-sf-4x500"),
            ("selfplay", "bot:greedy"),
        ]

    bots = {}
    xs, ys, vs, bs, legals = [], [], [], [], []
    for g in range(n_games):
        a, b_spec = rng.choice(matchups)
        if rng.random() < 0.5:
            a, b_spec = b_spec, a
        for spec in (a, b_spec):
            if spec not in bots:
                bots[spec] = NoisyAgent(selfplay_dir) if spec == "selfplay" else make_bot(spec)
        players = {"white": bots[a], "black": bots[b_spec]}
        players["white"].reset("white", rng.randrange(1 << 30))
        players["black"].reset("black", rng.randrange(1 << 30))
        mem = {"white": Memory(), "black": Memory()}
        game = Game()
        while not game.over:
            obs = game.observation()
            c = obs["color"]
            mem[c].update(obs)
            if rng.random() < keep:
                label, val = teacher_label(engine, game, nodes)
                if label is not None:
                    if len(label) == 5:
                        label = label[:4] + "q"
                    mask = np.zeros(N_MOVES, np.uint8)
                    mask[list(legal_indices(obs))] = 1
                    xs.append(encode(obs, mem[c].last_seen, mem[c].remaining()).astype(np.float16))
                    ys.append(move_index(label, c))
                    vs.append(val)
                    bs.append(enemy_belief_target(game.board, c))
                    legals.append(np.packbits(mask))
            game.play(players[c].act(obs))
        if (g + 1) % 50 == 0:
            print(f"worker {wid}: {g + 1}/{n_games} games, {len(ys)} positions", flush=True)
    engine.quit()
    for bot in bots.values():
        bot.close()
    path = os.path.join(out, f"shard_{seed}_{wid}.npz")
    np.savez_compressed(
        path,
        x=np.stack(xs),
        y=np.array(ys, np.int16),
        v=np.array(vs, np.float32),
        b=np.stack(bs),
        legal=np.stack(legals),
    )
    return len(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--nodes", type=int, default=5000)
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--out", default="data/dagger_v1")
    ap.add_argument("--selfplay-agent", default="agents/phase1-se")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    per = [args.games // args.workers + (1 if i < args.games % args.workers else 0) for i in range(args.workers)]
    jobs = [(i, per[i], args.nodes, args.keep, args.out, args.seed, args.selfplay_agent) for i in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        n = sum(pool.map(worker, jobs))
    print(f"wrote {n} positions to {args.out}")


if __name__ == "__main__":
    main()