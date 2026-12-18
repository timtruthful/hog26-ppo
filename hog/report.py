"""Summarises a run's log.jsonl in windows of updates: python hog/report.py RUN [WINDOW]"""
import json
import sys
from pathlib import Path

import numpy as np

run = sys.argv[1]
win = int(sys.argv[2]) if len(sys.argv) > 2 else 50
L = [json.loads(line) for line in open(Path(__file__).resolve().parent.parent / "runs" / run / "log.jsonl")]
# a resumed run repeats the updates after its last checkpoint: keep the last record of each
_last = {r["update"]: r for r in L}
L = [_last[u] for u in sorted(_last)]
_w = 0.0
for r in L:  # cumulative training wall time, rebuilt from per-update times (older logs lack wall_h)
    _w += r["t_roll"] + r["t_learn"]
    r["wall_h_cum"] = _w / 3600


def agg(rs, k, nd=3):
    v = [r[k] for r in rs if k in r]
    return round(float(np.mean(v)), nd) if v else None


def wsum(rs, k, n):
    num = sum(r.get(k, 0) * r.get(n, 0) for r in rs)
    den = sum(r.get(n, 0) for r in rs)
    return (round(num / den, 3), den) if den else (None, 0)


print("update sim_h  wall_h h/wall ent_f ent_t  kl     vf    len_s plays crowns  bot_win(n)  pool_win(n)")
for i in range(0, len(L), win):
    rs = L[i:i + win]
    bw, bn = wsum(rs, "bot_win", "bot_n")
    pw, pn = wsum(rs, "pool_win", "pool_n")
    print(f"{rs[-1]['update']:6d} {rs[-1]["sim_h"]:7.0f} {rs[-1]['wall_h_cum']:6.2f} {agg(rs, 'sim_h_per_wall_h', 0):6} {agg(rs, 'ent_f')} {agg(rs, 'ent_t')} "
          f"{agg(rs, 'kl', 4)} {agg(rs, 'vf')} {agg(rs, 'ep_len_s', 0)} {agg(rs, 'plays_per_ep', 1)} {agg(rs, 'self_crowns', 2)} "
          f"{bw}({bn}) {pw}({pn})")
