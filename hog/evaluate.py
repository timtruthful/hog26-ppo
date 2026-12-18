"""Head-to-head evaluation: checkpoint vs checkpoint or vs the scripted bot.

  python hog/evaluate.py --a runs/X/latest.pt --b bot --games 64
  python hog/evaluate.py --a runs/X/latest.pt --b runs/X/pool/u000100.pt --games 64

Each policy plays as exported: the first choice drawn from its probabilities, the tile its most
likely (``--sample-tiles`` draws it). Seats alternate across games.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DECK, MAX_ENTITIES, make_vector  # noqa: E402
from model import HogNet, Layout, sample  # noqa: E402


def load_policy(spec, layout, dev):
    if spec in ("bot", "random", "wait"):
        return spec
    net = HogNet(layout).to(dev)
    sd = torch.load(spec, map_location=dev, weights_only=False)
    net.load_state_dict(sd["net"] if "net" in sd else sd)
    net.eval()
    return net


@torch.no_grad()
def play(vec, pols, games, dev, layout, sample_tiles=False, seed=7, bot=None):
    N = vec.count
    S = 2 * N
    O = layout.obs_ints
    vec.set_autoreset(True)
    quota = np.full(N, games // N)
    quota[: games % N] += 1
    done_count = np.zeros(N, dtype=int)
    rng = np.random.default_rng(seed)
    # env i: policy A on seat (i % 2)
    results = []  # +1 a wins, -1 b wins, 0 draw
    started = 0
    seeds = [seed * 1000 + i for i in range(N)]
    vec.reset(seeds, DECK, DECK)
    started = N
    active = quota > 0
    a_seat = np.arange(N) % 2
    crowns = []
    while active.any():
        obs = vec.observations.reshape(S, -1)
        mask = vec.masks.reshape(S, -1)
        acts = np.zeros(S, dtype=np.int32)
        o = torch.from_numpy(np.ascontiguousarray(obs[:, :O])).to(dev)
        m = torch.from_numpy(np.ascontiguousarray(mask)).to(dev)
        for who, pol in enumerate(pols):
            seats = np.array([2 * i + (a_seat[i] if who == 0 else 1 - a_seat[i]) for i in range(N)])
            if isinstance(pol, str):
                for k in seats:
                    if pol == "bot":
                        acts[k] = bot(obs[k], mask[k], rng)
                    elif pol == "random":
                        open_ = np.nonzero(mask[k])[0]
                        acts[k] = rng.choice(open_) if rng.random() < 0.3 else 0
                    else:
                        acts[k] = 0
            else:
                st = torch.from_numpy(seats).to(dev)
                with torch.autocast("cuda", enabled=False):
                    f, t, _ = pol(o[st], m[st])
                st_ = sample_tiles if isinstance(sample_tiles, bool) else sample_tiles[who]
                acts[seats] = sample(f, t, greedy_tiles=not st_).cpu().numpy()
        vec.actions[:] = acts.reshape(N, 2)
        vec.step()
        for i in np.nonzero(vec.dones.astype(bool) & active)[0]:
            w = int(vec.infos[i, 2])
            results.append(0 if w not in (0, 1) else (1 if w == a_seat[i] else -1))
            c = vec.infos[i, 3:5]
            crowns.append((int(c[a_seat[i]]), int(c[1 - a_seat[i]])))
            done_count[i] += 1
            if done_count[i] >= quota[i]:
                active[i] = False
    r = np.array(results)
    return dict(games=len(r), a_win=float((r == 1).mean()), b_win=float((r == -1).mean()),
                draw=float((r == 0).mean()), a_crowns=float(np.mean([c[0] for c in crowns])),
                b_crowns=float(np.mean([c[1] for c in crowns])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sample-tiles", action="store_true")
    ap.add_argument("--sample-tiles-a", action="store_true", help="only A samples its tiles")
    a = ap.parse_args()
    dev = torch.device("cuda")
    vec = make_vector(min(a.envs, a.games), 4)
    layout = Layout(vec.metadata, MAX_ENTITIES)
    from crforge_env import ScriptedBot

    bot = ScriptedBot()
    bot.bind(vec)
    pols = [load_policy(a.a, layout, dev), load_policy(a.b, layout, dev)]
    stl = (True, False) if a.sample_tiles_a else a.sample_tiles
    print(play(vec, pols, a.games, dev, layout, stl, a.seed, bot))


if __name__ == "__main__":
    main()
