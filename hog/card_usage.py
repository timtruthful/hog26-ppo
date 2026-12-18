"""Which cards a checkpoint plays in self-play: python hog/card_usage.py CKPT [games]"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DECK, MAX_ENTITIES, make_vector  # noqa: E402
from model import HogNet, Layout, sample  # noqa: E402

ck, games = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32
dev = torch.device("cuda")
vec = make_vector(32, 4)
L = Layout(vec.metadata, MAX_ENTITIES)
names = vec.metadata["vocabulary"]["names"]
hc = L.h["hand_card"]
net = HogNet(L).to(dev)
sd = torch.load(ck, map_location=dev, weights_only=False)
net.load_state_dict(sd["net"] if "net" in sd else sd)
net.eval()
vec.set_autoreset(True)
vec.reset([77 + i for i in range(32)], DECK, DECK)
cnt, done, held = Counter(), 0, Counter()
S = 64
while done < games:
    obs = vec.observations.reshape(S, -1)
    o = torch.from_numpy(np.ascontiguousarray(obs[:, : L.obs_ints])).to(dev)
    m = torch.from_numpy(np.ascontiguousarray(vec.masks.reshape(S, -1))).to(dev)
    with torch.no_grad():
        f, t, _ = net(o, m)
    a = sample(f, t, greedy_tiles=True).cpu().numpy()
    for k in np.nonzero((a > 0) & (a < 2305))[0]:
        slot = (a[k] - 1) // 576
        cid = obs[k, hc[slot]]
        cnt[names[cid] if 0 <= cid < len(names) else cid] += 1
    vec.actions[:] = a.reshape(32, 2)
    vec.step()
    done += int(vec.dones.sum())
tot = sum(cnt.values())
print(f"{done} games, {tot} plays: " + ", ".join(f"{k} {v / tot:.1%}" for k, v in cnt.most_common()))
