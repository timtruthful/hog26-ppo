"""Checks hog/mirror.py against the simulator: battle B plays the mirror of battle A's plays from the
same seed; the mirror of A's observation and mask must equal B's at every step."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DECK, make_vector  # noqa: E402
from mirror import Mirror  # noqa: E402

vec = make_vector(2, 2)
md = vec.metadata
O = md["schema"]["seat_ints"]
M = Mirror(md, O, "cpu")
hf = md["schema"]["header_fields"]
vec.set_autoreset(False)
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
seed = int(rng.integers(1, 10**6))
vec.reset([seed, seed], DECK, DECK)
bad = 0
steps = 0
fields = None
for step in range(2000):
    oa = torch.from_numpy(vec.observations[0].copy())
    ob = torch.from_numpy(vec.observations[1].copy())
    ma = torch.from_numpy(vec.masks[0].copy())
    mb = torch.from_numpy(vec.masks[1].copy())
    moa = M.obs(oa)
    # an idle king tower's reference target breaks a tie between the two princess towers by row
    # order, the engine's one asymmetry here: leave the kings' target fields out of the check
    ef = md["schema"]["entity_fields"]
    for seat_ in range(2):
        for r in range(6):
            base = M.H + r * M.EI
            if int(ob[seat_, base + ef.index("kind")]) == 2 and int(ob[seat_, base + ef.index("x")]) == M.W // 2:
                for fn in ("target", "target_x", "target_y"):
                    moa[seat_, base + ef.index(fn)] = ob[seat_, base + ef.index(fn)]
    if bool(((moa - ob).abs() > 2).any()) or not torch.equal(M.mask(ma), mb):
        d = torch.nonzero((moa - ob).abs() > 2)
        if bad < 5:
            print("step", step, "obs diffs", len(d), "mask diffs", int((M.mask(ma) != mb).sum()))
            for s_, i in d[:8].tolist():
                if i < len(hf):
                    name = hf[i]
                else:
                    name = f"ent{(i - M.H) // M.EI}.{md['schema']['entity_fields'][(i - M.H) % M.EI]}"
                print("   seat", s_, name, "mirrored A", int(moa[s_, i]), "B", int(ob[s_, i]), "A", int(oa[s_, i]))
        bad += 1
    acts = np.zeros((2, 2), dtype=np.int64)
    for seat in range(2):
        op = np.nonzero(vec.masks[0, seat])[0]
        if rng.random() < 0.25 and len(op) > 1:
            acts[0, seat] = rng.choice(op[op > 0])
    acts[1] = M.perm_np[acts[0]]
    vec.actions[:] = acts.astype(np.int32)
    vec.step()
    steps += 1
    if vec.dones.any():
        break
print(f"seed {seed}: {steps} steps, {bad} mismatching steps, dones {vec.dones.tolist()}, winners {vec.infos[:, 2].tolist()}")
