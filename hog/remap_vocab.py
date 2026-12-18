"""Move a checkpoint to another data version's ids: python hog/remap_vocab.py CKPT OLD_META NEW_META OUT

The observation names cards, units, projectiles and buffs by their position in a sorted list of the
tables' rows, so another data version numbers most of them differently. Only the two embedding tables
read those ids: each learned row moves to its name's new id. A name the old tables lack keeps a fresh
embedding (the model never saw it either way); id -1 (no card) stays row 0.
"""
import json
import sys

import torch


def remap(old: torch.Tensor, old_names: list[str], new_names: list[str], seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    new = torch.randn(len(new_names) + 1, old.shape[1], generator=g)  # nn.Embedding's default init
    new[0] = old[0]
    where = {n: i for i, n in enumerate(old_names)}
    kept = 0
    for j, n in enumerate(new_names):
        i = where.get(n)
        if i is not None:
            new[j + 1] = old[i + 1]
            kept += 1
    return new, kept


def main():
    ck_path, old_meta, new_meta, out = sys.argv[1:5]
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd = dict(ck["net"] if "net" in ck else ck)
    om, nm = json.load(open(old_meta)), json.load(open(new_meta))
    if om["schema"] != nm["schema"]:
        sys.exit("the observation schemas differ: remapping ids is not enough")
    for key, field, seed in (("card_emb.weight", "names", 1), ("buff_emb.weight", "buff_names", 2)):
        o, n = om["vocabulary"][field], nm["vocabulary"][field]
        sd[key], kept = remap(sd[key], o, n, seed)
        print(f"{key}: {len(o)} -> {len(n)} names, {kept} carried over by name")
    torch.save(dict(net=sd, remapped_from=ck_path, data_version=nm["vocabulary"].get("data_version")), out)
    print("wrote", out)


if __name__ == "__main__":
    main()
