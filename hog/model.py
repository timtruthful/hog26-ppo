"""The policy/value network for the Hog 2.6 mirror.

It reads a seat's raw int32 observation (the first ``HEADER + MAX_ENTITIES * 34`` integers are
enough) and its uint8/bool mask, and gives the factored policy the crforge desktop expects:

- ``first_logits`` (B, 7): wait, hand slot 0..3, champion ability 0..1
- ``tile_logits`` (B, 4, 576): each hand slot's tile, ``row * 18 + col`` in the seat's frame
- ``value`` (B,)

Every op is ONNX-exportable (no bit ops on ints, scatter as ScatterElements add).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

COLS, ROWS = 18, 32
CCOLS, CROWS = 9, 16
CELLS = CCOLS * CROWS
TILES = COLS * ROWS
HAND = 4
NEG = -1e9


class Layout:
    """The integer offsets the network reads, from the vector's metadata."""

    def __init__(self, metadata: dict, max_entities: int):
        s = metadata["schema"]
        self.header_ints = int(s["header_ints"])
        self.entity_ints = int(s["entity_ints"])
        self.max_entities = max_entities
        self.obs_ints = self.header_ints + max_entities * self.entity_ints
        self.vocab = len(metadata["vocabulary"]["names"])
        self.buffs = len(metadata["vocabulary"]["buff_names"])
        h: dict[str, list[int]] = {}
        for i, f in enumerate(s["header_fields"]):
            h.setdefault(f, []).append(i)
        self.h = h
        self.e = {f: i for i, f in enumerate(s["entity_fields"])}
        self.n_states = len(s["state_names"])
        self.n_flags = len(s["flag_names"])


def mlp(sizes, act=nn.ReLU, last_act=True):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


def bits(x: torch.Tensor, n: int) -> torch.Tensor:
    """The low ``n`` bits of a non-negative float tensor, as floats, along a new last axis."""
    pw = torch.pow(2.0, torch.arange(n, device=x.device, dtype=torch.float32))
    q = torch.floor(x.unsqueeze(-1) / pw)
    return q - 2.0 * torch.floor(q / 2.0)


def onehot(x: torch.Tensor, low: int, n: int) -> torch.Tensor:
    r = torch.arange(low, low + n, device=x.device, dtype=x.dtype)
    return (x.unsqueeze(-1) == r).float()


class HogNet(nn.Module):
    def __init__(self, layout: Layout, emb: int = 32, ent: int = 64, conv: int = 32, trunk: int = 256,
                 q: int = 32):
        super().__init__()
        L = self.L = layout
        self.emb_dim = emb
        self.card_emb = nn.Embedding(L.vocab + 1, emb)
        self.buff_emb = nn.Embedding(L.buffs + 1, 8)
        # entity encoder
        ent_in = emb + 4 + 3 + L.n_states + 1 + L.n_flags + 33 + 3 * 8
        self.ent_mlp = mlp([ent_in, 96, ent])
        # spatial: a coarse 16 x 9 grid of 2 x 2 tiles
        self.pos_c = nn.Parameter(torch.randn(1, 16, CROWS, CCOLS) * 0.1)
        self.conv1 = nn.Conv2d(ent + 16, conv, 3, padding=1)
        self.conv2 = nn.Conv2d(conv, conv, 3, padding=1)
        self.conv3 = nn.Conv2d(conv, conv, 3, padding=1)
        self.conv_fc = nn.Linear(conv * CROWS * CCOLS, trunk)
        # header
        hdr_in = self._header_size()
        self.hdr_mlp = mlp([hdr_in, 384, trunk])
        self.trunk = mlp([trunk * 2 + 2 * ent, trunk, trunk])
        # heads
        self.wait_head = nn.Linear(trunk, 1)
        self.slot_head = mlp([trunk + emb + 2, 128, 1], last_act=False)
        self.qe, self.qc, self.qp = ent, conv, 16
        self.pos_t = nn.Parameter(torch.randn(16, TILES) * 0.1)
        self.tile_query = mlp([trunk + emb + 2, 192, ent + conv + 16], last_act=False)
        self.tile_prior = nn.Linear(emb, TILES)
        self.value_head = mlp([trunk, 128, 1], last_act=False)
        for name, idx in L.h.items():
            if len(idx) > 1 and idx != list(range(idx[0], idx[-1] + 1)):
                self.register_buffer("hidx_" + name, torch.tensor(idx, dtype=torch.long), persistent=False)
        r = torch.arange(TILES) // COLS
        c = torch.arange(TILES) % COLS
        self.register_buffer("tile_to_cell", (r // 2) * CCOLS + c // 2, persistent=False)
        self.q = q

    # ------------------------------------------------------------------ header
    def _header_size(self):
        e = self.emb_dim
        n = 0
        n += 6  # elixir, reserved, crowns x2, enemy_elixir, enemy_play_count
        n += HAND * (e + 2)  # hand card, cost, pending
        n += e + 1  # next card, refill
        n += 4 * e  # queue
        n += 12  # towers: hp frac x6, alive x6
        n += 7  # clock
        n += 4 * (e + 3) + 1  # pending rows, count
        n += 8 * (e + 6 + 4)  # enemy plays: card, ticks, x, y, has point, point_ticks, kinds(?) flags(4)
        n += e  # enemy seen mean
        n += 3  # last refusal flags
        return n

    def _hcol(self, obs, name):
        idx = self.L.h[name]
        if len(idx) == 1:
            return obs[:, idx[0]].float().unsqueeze(1)
        if idx == list(range(idx[0], idx[-1] + 1)):
            return obs[:, idx[0]:idx[-1] + 1].float()
        return obs.index_select(1, getattr(self, "hidx_" + name)).float()

    def _card(self, ids):
        return self.card_emb((ids.long() + 1).clamp(0, self.L.vocab))

    def header(self, obs):
        B = obs.shape[0]
        c = lambda n: self._hcol(obs, n)  # noqa: E731
        feats = []
        feats.append(c("elixir") / 1e5)
        feats.append(c("elixir_reserved") / 1e5)
        feats.append(c("crowns") / 3.0)
        feats.append(c("crowns_enemy") / 3.0)
        feats.append(c("enemy_elixir") / 1e5)
        feats.append(c("enemy_play_count") / 30.0)
        hand = c("hand_card")
        hand_e = self._card(hand)  # B,4,e
        cost = c("hand_cost") / 10.0
        pend = c("hand_pending")
        feats.append(torch.cat([hand_e, cost.unsqueeze(-1), pend.unsqueeze(-1)], -1).reshape(B, -1))
        feats.append(self._card(c("next_card")).reshape(B, -1))
        feats.append(c("hand_refill_ms") / 1000.0)
        feats.append(self._card(c("queue")).reshape(B, -1))
        tw = ["own_king", "own_left", "own_right", "enemy_king", "enemy_left", "enemy_right"]
        hp = torch.cat([c(f"{n}_hp") for n in tw], 1)
        mx = torch.cat([c(f"{n}_max_hp") for n in tw], 1)
        feats.append(hp / mx.clamp(min=1.0))
        feats.append((hp > 0).float())
        feats.append(torch.cat([
            c("time_ms") / 180000.0, c("section_left_ms") / 60000.0, c("full_bar_ms") / 3000.0,
            c("overtime"), c("play_open_in_ticks") / 60.0, c("section") / 4.0, c("section_type") / 4.0,
        ], 1))
        pc = c("pending_card")
        px = c("pending_x") / 18000.0
        py = c("pending_y") / 32000.0
        pt = c("pending_ticks") / 20.0
        feats.append(torch.cat([self._card(pc), px.unsqueeze(-1), py.unsqueeze(-1), pt.unsqueeze(-1)], -1)
                     .reshape(B, -1))
        feats.append(c("pending_count") / 4.0)
        ec = c("enemy_play_card")
        et = c("enemy_play_ticks")
        ex = c("enemy_play_x")
        ey = c("enemy_play_y")
        ek = c("enemy_play_kind")
        ef = c("enemy_play_flags")
        ept = c("enemy_play_point_ticks")
        has_pt = (ex >= 0).float()
        efb = bits(ef.clamp(min=0), 4)
        eparts = torch.cat([
            self._card(ec),
            (torch.log1p(et.clamp(min=0)) / 6.0).unsqueeze(-1),
            (ex.clamp(min=0) / 18000.0).unsqueeze(-1),
            (ey.clamp(min=0) / 32000.0).unsqueeze(-1),
            has_pt.unsqueeze(-1),
            (torch.log1p(ept.clamp(min=0)) / 6.0).unsqueeze(-1),
            (ek / 5.0).unsqueeze(-1),
            efb,
        ], -1)
        feats.append(eparts.reshape(B, -1))
        seen = c("enemy_seen")
        seen_valid = (seen >= 0).float().unsqueeze(-1)
        feats.append((self._card(seen) * seen_valid).sum(1) / seen_valid.sum(1).clamp(min=1.0))
        lr = c("last_refusal")
        feats.append(torch.cat([(lr > 0).float(), (c("last_run_refusal") > 0).float(), c("illegal").clamp(max=1.0)], 1))
        return torch.cat(feats, 1), hand_e, cost, pend

    # ------------------------------------------------------------------ entities
    def entities(self, obs):
        L = self.L
        B = obs.shape[0]
        ent = obs[:, L.header_ints:L.header_ints + L.max_entities * L.entity_ints].reshape(
            B, L.max_entities, L.entity_ints).float()
        g = lambda n: ent[:, :, L.e[n]]  # noqa: E731
        count = obs[:, L.h["entity_count"][0]].float()
        valid = (torch.arange(L.max_entities, device=obs.device).float().unsqueeze(0) < count.unsqueeze(1)).float()
        x = g("x")
        y = g("y")
        hp = g("hp")
        mhp = g("max_hp")
        sh = g("shield")
        known = (hp >= 0).float()
        tx = g("target_x")
        ty = g("target_y")
        has_t = (g("target") >= 0).float()
        ax = g("aim_x")
        ay = g("aim_y")
        aim_known = ((ax != 0) | (ay != 0)).float() * (ax >= 0).float()
        num = torch.stack([
            x / 18000.0, y / 32000.0,
            known * hp / mhp.clamp(min=1.0), 1.0 - known,
            torch.log1p(mhp.clamp(min=0)) / 8.0, torch.log1p(sh.clamp(min=0)) / 8.0,
            g("level") / 16.0,
            g("dx") / 500.0, g("dy") / 500.0,
            has_t, has_t * (tx - x) / 6000.0, has_t * (ty - y) / 6000.0,
            g("deploy_ms") / 1000.0, g("attack_ms") / 2000.0, g("load_ms") / 1000.0,
            g("speed_percent") / 100.0, g("hit_speed_percent") / 100.0,
            g("buff_count") / 3.0,
            g("buff_ms_0").clamp(min=-1) / 1000.0, g("buff_ms_1").clamp(min=-1) / 1000.0,
            g("buff_ms_2").clamp(min=-1) / 1000.0,
            aim_known, aim_known * (ax - x) / 6000.0, aim_known * (ay - y) / 6000.0,
            aim_known * ax / 18000.0, aim_known * ay / 32000.0,
            g("time_left_ms") / 1000.0, g("radius") / 3000.0,
            (g("ability_ticks") >= 0).float(),
            (g("row") < 0).float(),
            (x / 1000.0 - torch.floor(x / 1000.0)), (y / 1000.0 - torch.floor(y / 1000.0)),
            (y > 16000).float(),
        ], -1)
        kind = onehot(g("kind"), 1, 4)
        side = onehot(g("side"), 0, 3)
        state = onehot(g("state"), -1, L.n_states + 1)
        flags = bits(g("flags").clamp(min=0), L.n_flags)
        row = self.card_emb((g("row").long() + 1).clamp(0, L.vocab))
        buffs = torch.cat([self.buff_emb((g(f"buff_{k}").long() + 1).clamp(0, L.buffs)) for k in range(3)], -1)
        feat = torch.cat([row, kind, side, state, flags, num, buffs], -1)
        e = self.ent_mlp(feat) * valid.unsqueeze(-1)
        col = torch.clamp(torch.floor(x / 1000.0), 0, COLS - 1)
        rw = torch.clamp(torch.floor(y / 1000.0), 0, ROWS - 1)
        tile = (rw * COLS + col).long()
        cell = (torch.floor(rw / 2.0) * CCOLS + torch.floor(col / 2.0)).long()
        return e, valid, tile, cell, g("side")

    # ------------------------------------------------------------------ forward
    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        """obs int32 (B, >= obs_ints); mask bool/uint8 (B, 2307). Returns masked logits and value."""
        B = obs.shape[0]
        hdr, hand_e, cost, pend = self.header(obs)
        e, valid, tile, cell, side = self.entities(obs)
        D = e.shape[-1]
        grid = torch.zeros(B, CELLS, D, device=obs.device, dtype=e.dtype)
        grid = grid.scatter_add(1, cell.unsqueeze(-1).expand(-1, -1, D), e)
        grid = grid.transpose(1, 2).reshape(B, D, CROWS, CCOLS)
        g0 = torch.cat([grid, self.pos_c.expand(B, -1, -1, -1)], 1)
        h1 = F.relu(self.conv1(g0))
        h2 = F.relu(self.conv2(h1))
        h3 = F.relu(self.conv3(h2) + h1)
        conv_vec = F.relu(self.conv_fc(h3.reshape(B, -1)))
        own = (side == 0).float().unsqueeze(-1) * valid.unsqueeze(-1)
        enemy = (side == 1).float().unsqueeze(-1) * valid.unsqueeze(-1)
        pool_own = (e * own).sum(1) / own.sum(1).clamp(min=1.0)
        pool_en = (e * enemy).sum(1) / enemy.sum(1).clamp(min=1.0)
        hdr_vec = self.hdr_mlp(hdr)
        z = self.trunk(torch.cat([hdr_vec, conv_vec, pool_own, pool_en], 1))
        # first choice
        zc = z.unsqueeze(1).expand(-1, HAND, -1)
        slot_in = torch.cat([zc, hand_e, cost.unsqueeze(-1), pend.unsqueeze(-1)], -1)
        slot_logit = self.slot_head(slot_in).squeeze(-1)  # B,4
        wait_logit = self.wait_head(z)  # B,1
        m = mask.bool()
        tile_mask = m[:, 1:1 + HAND * TILES].reshape(B, HAND, TILES)
        slot_open = tile_mask.any(-1)
        ab_open = m[:, 1 + HAND * TILES:1 + HAND * TILES + 2]
        first = torch.cat([wait_logit, slot_logit, torch.zeros(B, 2, device=obs.device, dtype=z.dtype)], 1).float()
        first_mask = torch.cat([m[:, 0:1], slot_open, ab_open], 1)
        first = torch.where(first_mask, first, torch.full_like(first, NEG))
        # tiles: (query . features) factored over entities, coarse cells and tile positions
        qv = self.tile_query(slot_in)  # B,4,qe+qc+qp
        q_e = qv[:, :, :self.qe]
        q_c = qv[:, :, self.qe:self.qe + self.qc]
        q_p = qv[:, :, self.qe + self.qc:]
        ent_score = torch.bmm(q_e, e.transpose(1, 2))  # B,4,N
        ent_tiles = torch.zeros(B, HAND, TILES, device=obs.device, dtype=ent_score.dtype)
        ent_tiles = ent_tiles.scatter_add(2, tile.unsqueeze(1).expand(-1, HAND, -1), ent_score)
        cell_score = torch.bmm(q_c, h3.reshape(B, self.qc, CELLS))  # B,4,CELLS
        cell_tiles = cell_score[:, :, self.tile_to_cell]
        pos_tiles = torch.matmul(q_p, self.pos_t)
        tl = ((ent_tiles + cell_tiles + pos_tiles) / 8.0 + self.tile_prior(hand_e)).float()
        tl = torch.where(tile_mask, tl, torch.full_like(tl, NEG))
        value = self.value_head(z).squeeze(-1).float()
        return first, tl, value


def dist_logp_entropy(first, tiles, action):
    """Log-probability of flat actions and the policy's entropy under the factored policy."""
    B = first.shape[0]
    lf = F.log_softmax(first.float(), -1)
    lt = F.log_softmax(tiles.float(), -1)
    choice = torch.zeros_like(action)
    is_play = (action >= 1) & (action < 1 + HAND * TILES)
    slot = torch.where(is_play, (action - 1) // TILES, torch.zeros_like(action))
    tile = torch.where(is_play, (action - 1) % TILES, torch.zeros_like(action))
    choice = torch.where(is_play, slot + 1, choice)
    is_ab = action >= 1 + HAND * TILES
    choice = torch.where(is_ab, action - (1 + HAND * TILES) + 1 + HAND, choice)
    logp = lf.gather(1, choice.unsqueeze(1)).squeeze(1)
    lt_slot = lt[torch.arange(B, device=first.device), slot]  # B,T
    logp = logp + torch.where(is_play, lt_slot.gather(1, tile.unsqueeze(1)).squeeze(1), torch.zeros_like(logp))
    pf = lf.exp()
    ent_first = -(pf * lf).sum(-1)
    pt = lt.exp()
    ent_tiles = -(pt * lt).sum(-1)  # B,4
    ent_tile = (pf[:, 1:1 + HAND] * ent_tiles).sum(-1)
    return logp, ent_first, ent_tile


@torch.no_grad()
def sample(first, tiles, greedy_tiles: bool = False):
    """Draws flat actions from the factored policy."""
    B = first.shape[0]
    pf = F.softmax(first.float(), -1)
    choice = torch.multinomial(pf, 1).squeeze(1)
    is_play = (choice >= 1) & (choice <= HAND)
    slot = (choice - 1).clamp(0, HAND - 1)
    tl = tiles[torch.arange(B, device=first.device), slot].float()
    if greedy_tiles:
        tile = tl.argmax(-1)
    else:
        tile = torch.multinomial(F.softmax(tl, -1), 1).squeeze(1)
    action = torch.zeros_like(choice)
    action = torch.where(is_play, 1 + slot * TILES + tile, action)
    action = torch.where(choice > HAND, 1 + HAND * TILES + (choice - HAND - 1), action)
    return action


def sample_gumbel(first, tiles):
    """Draws flat actions with the Gumbel-max trick (CUDA-graph friendly, no multinomial)."""
    B = first.shape[0]
    u1 = torch.rand_like(first).clamp(1e-10, 1.0)
    choice = torch.argmax(first - torch.log(-torch.log(u1)), -1)
    is_play = (choice >= 1) & (choice <= HAND)
    slot = (choice - 1).clamp(0, HAND - 1)
    tl = tiles.gather(1, slot.view(B, 1, 1).expand(-1, 1, TILES)).squeeze(1)
    u2 = torch.rand_like(tl).clamp(1e-10, 1.0)
    tile = torch.argmax(tl - torch.log(-torch.log(u2)), -1)
    action = torch.zeros_like(choice)
    action = torch.where(is_play, 1 + slot * TILES + tile, action)
    action = torch.where(choice > HAND, 1 + HAND * TILES + (choice - HAND - 1), action)
    return action


class GraphPolicy:
    """A net's rollout forward and sampling for a fixed batch, captured as one CUDA graph."""

    def __init__(self, net, batch: int, obs_ints: int, actions: int, device):
        self.net = net
        self.obs = torch.zeros(batch, obs_ints, dtype=torch.int32, device=device)
        self.mask = torch.zeros(batch, actions, dtype=torch.uint8, device=device)
        self.mask[:, 0] = 1
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(s):
            for _ in range(3):
                self._run()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            self.out = self._run()

    def _run(self):
        first, tiles, value = self.net(self.obs, self.mask)
        act = sample_gumbel(first, tiles)
        logp, _, _ = dist_logp_entropy(first, tiles, act)
        return act, logp, value

    def __call__(self, obs, mask):
        self.obs.copy_(obs, non_blocking=True)
        self.mask.copy_(mask, non_blocking=True)
        self.graph.replay()
        return self.out
