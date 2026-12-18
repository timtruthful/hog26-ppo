"""Left-right mirror of a seat's observation, mask and action (the arena is symmetric along its width).

Every point in the observation is in the seat's frame, x in [0, width_units): a mirror is x -> W - x on
used rows, dx -> -dx, and the left and right towers swap. A tile (row, col) becomes (row, 17 - col).
Checked against the simulator by hog/mirror_check.py (mirrored plays give the mirrored battle).
"""

from __future__ import annotations

import numpy as np
import torch


class Mirror:
    def __init__(self, metadata: dict, obs_ints: int, device):
        s = metadata["schema"]
        self.W = int(s["scales"]["width_units"])
        cols, rows = int(s["cols"]), int(s["rows"])
        hand = int(s["hand_slots"])
        hf = s["header_fields"]
        idx: dict[str, list[int]] = {}
        for i, f in enumerate(hf):
            idx.setdefault(f, []).append(i)

        def t(names):
            return torch.tensor([i for n in names for i in idx[n]], dtype=torch.long, device=device)

        self.swap_a = t(["own_left_hp", "own_left_max_hp", "enemy_left_hp", "enemy_left_max_hp"])
        self.swap_b = t(["own_right_hp", "own_right_max_hp", "enemy_right_hp", "enemy_right_max_hp"])
        self.pend_card, self.pend_x = t(["pending_card"]), t(["pending_x"])
        self.ep_kind, self.ep_x = t(["enemy_play_kind"]), t(["enemy_play_x"])
        self.count = idx["entity_count"][0]
        self.H = int(s["header_ints"])
        self.EI = int(s["entity_ints"])
        self.R = (obs_ints - self.H) // self.EI
        ef = {f: i for i, f in enumerate(s["entity_fields"])}
        self.f = ef
        tiles = rows * cols
        perm = np.arange(int(s["actions"]))
        for slot in range(hand):
            for r in range(rows):
                for c in range(cols):
                    perm[1 + slot * tiles + r * cols + c] = 1 + slot * tiles + r * cols + (cols - 1 - c)
        self.perm_np = perm
        self.perm = torch.from_numpy(perm).to(device)
        self.rows_ar = torch.arange(self.R, device=device)

    def obs(self, o: torch.Tensor) -> torch.Tensor:
        """o: (B, obs_ints) int32 -> mirrored copy."""
        W = self.W
        o = o.clone()
        a = o[:, self.swap_a].clone()
        o[:, self.swap_a] = o[:, self.swap_b]
        o[:, self.swap_b] = a
        px = o[:, self.pend_x]
        o[:, self.pend_x] = torch.where(o[:, self.pend_card] != -1, W - px, px)
        ex = o[:, self.ep_x]
        o[:, self.ep_x] = torch.where((o[:, self.ep_kind] != 0) & (ex != -1), W - ex, ex)
        E = o[:, self.H:self.H + self.R * self.EI].view(-1, self.R, self.EI)
        f = self.f
        valid = self.rows_ar[None, :] < o[:, self.count:self.count + 1]
        x = E[..., f["x"]]
        E[..., f["x"]] = torch.where(valid, W - x, x)
        E[..., f["dx"]] = torch.where(valid, -E[..., f["dx"]], E[..., f["dx"]])
        tx = E[..., f["target_x"]]
        E[..., f["target_x"]] = torch.where(valid & (E[..., f["target"]] != -1), W - tx, tx)
        ax, ay = E[..., f["aim_x"]], E[..., f["aim_y"]]
        E[..., f["aim_x"]] = torch.where(valid & ~((ax == 0) & (ay == 0)) & (ax != -1), W - ax, ax)
        self._swap_princess_rows(E, valid)
        return o

    def _swap_princess_rows(self, E: torch.Tensor, valid: torch.Tensor):
        """Towers are the first rows, in the battle's holder order (king, princess, princess per side);
        a mirrored battle lists the same towers in the same rows, so a side's two princess towers trade
        rows (each row keeps its id) and targets naming them trade ids."""
        f = self.f
        B = E.shape[0]
        K = min(6, self.R)
        T = E[:, :K]
        tower = valid[:, :K] & (T[..., f["kind"]] == 2) & (T[..., f["x"]] != self.W // 2)
        ar = torch.arange(K, device=E.device)
        bi = torch.arange(B, device=E.device)
        keep = [i for i in range(E.shape[-1]) if i != f["id"]]
        keep_t = torch.tensor(keep, device=E.device)
        for side in (0, 1):
            p = tower & (T[..., f["side"]] == side)
            both = p.sum(1) == 2
            if not bool(both.any()):
                continue
            big = torch.full_like(ar, K)[None, :].expand(B, K)
            first = torch.where(p, ar[None, :].expand(B, K), big).min(1).values
            second = torch.where(p, ar[None, :].expand(B, K), -1).max(1).values
            b = bi[both]
            r1, r2 = first[both], second[both]
            row1 = E[b, r1][:, keep_t].clone()
            row2 = E[b, r2][:, keep_t].clone()
            id1 = E[b, r1, f["id"]].clone()
            id2 = E[b, r2, f["id"]].clone()
            E[b[:, None], r1[:, None], keep_t[None, :]] = row2
            E[b[:, None], r2[:, None], keep_t[None, :]] = row1
            tg = E[b, :, f["target"]]
            v = valid[b]
            tg2 = torch.where(v & (tg == id1[:, None]), id2[:, None], tg)
            tg2 = torch.where(v & (tg == id2[:, None]), id1[:, None], tg2)
            E[b, :, f["target"]] = tg2

    def mask(self, m: torch.Tensor) -> torch.Tensor:
        return m[:, self.perm]

    def action(self, a: torch.Tensor) -> torch.Tensor:
        return self.perm[a]
