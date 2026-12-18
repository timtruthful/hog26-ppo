"""Exports a checkpoint to the ONNX file the crforge desktop plays (`--model <file.onnx>`).

  python hog/export_onnx.py --ckpt runs/X/latest.pt --metadata runs/X/metadata.json --out weights/X.onnx

``--stochastic`` (the default) adds Gumbel noise to the first choice's log-probabilities inside the
graph, so a reader that takes the most likely first choice (the desktop's default) plays the wait /
card timing as the trained policy draws it; the tile is drawn the same way (``--greedy-tiles`` keeps
the tile log-probabilities as they are, so the desktop takes the most likely tile). Sampled tiles
play as strong as the most likely ones in self-play (7000 h: 48/51 of 128) and are far less
predictable to a human. ``--raw`` exports the plain log-probabilities.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DECK, LEVEL, MAX_ENTITIES  # noqa: E402
from model import HogNet, Layout  # noqa: E402


class Export(nn.Module):
    def __init__(self, net: HogNet, stochastic: bool, temperature: float = 1.0, sample_tiles: bool = True):
        super().__init__()
        self.net = net
        self.stochastic = stochastic
        self.sample_tiles = stochastic and sample_tiles
        self.temperature = temperature

    def forward(self, observations, masks):
        first, tiles, value = self.net(observations, masks)
        first_logp = F.log_softmax(first, -1)
        if self.stochastic:
            u = torch.rand_like(first_logp).clamp(1e-6, 1.0 - 1e-6)
            g = -torch.log(-torch.log(u))
            noisy = first_logp / self.temperature + g
            noisy = torch.where(first_logp < -1e8, torch.full_like(noisy, -1e9), noisy)
            first_logp = F.log_softmax(noisy, -1)
            first_logp = torch.where(first_logp < -1e8, torch.full_like(first_logp, -1e9), first_logp)
        tile_logp = F.log_softmax(tiles, -1)
        if self.sample_tiles:
            u = torch.rand_like(tile_logp).clamp(1e-6, 1.0 - 1e-6)
            noisy = tile_logp - torch.log(-torch.log(u))
            noisy = torch.where(tile_logp < -1e8, torch.full_like(noisy, -1e9), noisy)
            tile_logp = F.log_softmax(noisy, -1)
            tile_logp = torch.where(tile_logp < -1e8, torch.full_like(tile_logp, -1e9), tile_logp)
        return first_logp, tile_logp, value


def export(ckpt: Path, metadata: Path, out: Path, stochastic: bool = True, name: str | None = None,
           sample_tiles: bool = True):
    import onnx

    meta = json.loads(Path(metadata).read_text())
    layout = Layout(meta, MAX_ENTITIES)
    net = HogNet(layout)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "net" in sd:
        sd = sd["net"]
    net.load_state_dict(sd)
    net.eval()
    model = Export(net, stochastic, sample_tiles=sample_tiles).eval()
    seat_ints = int(meta["schema"]["seat_ints"])
    actions = int(meta["schema"]["actions"])
    obs = torch.zeros(2, seat_ints, dtype=torch.int32)
    mask = torch.zeros(2, actions, dtype=torch.bool)
    mask[:, 0] = True
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.onnx")
    torch.onnx.export(
        model, (obs, mask), str(tmp), input_names=["observations", "masks"],
        output_names=["first_logp", "tile_logp", "value"],
        dynamic_axes={"observations": {0: "batch"}, "masks": {0: "batch"}, "first_logp": {0: "batch"},
                      "tile_logp": {0: "batch"}, "value": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    m = onnx.load(str(tmp))
    props = {
        "crforge.export_format": "1",
        "crforge.metadata": json.dumps(meta),
        "crforge.level": str(LEVEL),
        "crforge.tower_level": str(LEVEL),
        "crforge.deck": ",".join(DECK),
        "crforge.deck_slots": ",".join(["0"] * 8),
        "crforge.name": name or out.stem,
        "crforge.inputs": "observations,masks",
        "crforge.stochastic_first_choice": "1" if stochastic else "0",
        "crforge.stochastic_tile": "1" if (stochastic and sample_tiles) else "0",
    }
    del m.metadata_props[:]
    for k, v in props.items():
        p = m.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(m, str(out))
    tmp.unlink()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--name", default=None)
    ap.add_argument("--greedy-tiles", action="store_true")
    a = ap.parse_args()
    print(export(Path(a.ckpt), Path(a.metadata), Path(a.out), stochastic=not a.raw, name=a.name,
                 sample_tiles=not a.greedy_tiles))


if __name__ == "__main__":
    main()
