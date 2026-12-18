"""PPO self-play for the Hog 2.6 mirror on crforge.

Usage:
  python hog/train.py --run NAME [--resume] [--config cfg.json]

Training stops by itself at each check-in point of simulated game time (5000 h, then every 2000 h,
counted from the start of the run) after saving ``checkin_<hours>.pt``; resume with
``--resume`` (optionally with a changed ``--config``) to continue.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

torch.backends.cudnn.benchmark = True

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DECK, MAX_ENTITIES, RUNS, make_vector  # noqa: E402
from mirror import Mirror  # noqa: E402
from model import GraphPolicy, HogNet, Layout, dist_logp_entropy, sample  # noqa: E402

DEFAULT = dict(
    n_envs=192,
    threads=6,
    pool_envs=64,  # of n_envs: learner vs a frozen opponent (seat i % 2 learns)
    T=128,
    lr=2.5e-4,
    gamma=0.995,
    lam=0.95,
    clip=0.2,
    epochs=3,
    minibatch=2048,
    vf_coef=0.5,
    ent_first=0.01,
    ent_tile=0.002,
    max_grad=0.5,
    shape_tower=0.5,  # reward per whole tower's hit points (fraction) dealt minus taken
    leak_penalty=0.001,  # per decision at full elixir
    p_bot=0.1,
    shape_trade=0.0,  # potential: elixir + board value (cost x hp fraction), own minus enemy, per elixir
    mirror_aug=False,  # learn each sample and its left-right mirror
    ent_card=0.0,  # entropy bonus on which card/ability is played, given a play
    async_rollout=False,  # overlap the next rollout with learning (one update of policy lag)  # probability the pool group plays the scripted bot in a rollout
    opp_slots=4,
    slot_refresh_every=4,  # updates; one slot (round robin) is reloaded from the pool
    snapshot_every=25,  # updates
    ckpt_every=10,
    pool_size=30,
    seed=1,
)

CHECKINS = [5000.0 + 2000.0 * k for k in range(0, 500)]


def next_checkin(hours: float) -> float:
    for c in CHECKINS:
        if c > hours + 1e-9:
            return c
    return float("inf")


class Trainer:
    def __init__(self, run: str, cfg: dict, resume: bool):
        self.dir = RUNS / run
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "pool").mkdir(exist_ok=True)
        self.cfg = cfg
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        random.seed(cfg["seed"])
        self.dev = torch.device("cuda")
        N = self.N = cfg["n_envs"]
        self.vec = make_vector(N, cfg["threads"])
        self.vec.write_metadata(self.dir / "metadata.json")
        self.layout = Layout(self.vec.metadata, MAX_ENTITIES)
        self.mirror = Mirror(self.vec.metadata, self.layout.obs_ints, torch.device("cuda"))
        self.net = HogNet(self.layout).to(self.dev)
        self.opp_nets = [HogNet(self.layout).to(self.dev).eval() for _ in range(cfg["opp_slots"])]
        self.opp_names = ["none"] * cfg["opp_slots"]
        self.optim = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"], eps=1e-5)
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.sim_ticks = 0
        self.updates = 0
        self.wall_s = 0.0  # real seconds spent training (rollout + learn), across sessions
        self.pool: list[str] = []
        self.stats_hist: list[dict] = []
        if resume:
            self.load(self.dir / "latest.pt")
        for g in self.optim.param_groups:
            g["lr"] = cfg["lr"]
        from crforge_env import ScriptedBot

        self.bot = ScriptedBot()
        self.bot.bind(self.vec)
        self.rng = np.random.default_rng(cfg["seed"] + self.updates)
        s = self.vec.schema
        tw = ["own_king", "own_left", "own_right", "enemy_king", "enemy_left", "enemy_right"]
        self.i_tower_hp = [s.header[f"{n}_hp"][0] for n in tw]
        self.i_tower_max = [s.header[f"{n}_max_hp"][0] for n in tw]
        self.i_elixir = s.header["elixir"][0]
        self.i_play_open = s.header["play_open_in_ticks"][0]
        self.info_tick = s.info["tick"]
        self.info_reset = s.info["reset"]
        self.info_winner = s.info["winner"]
        self.info_trunc = s.info["truncated"]
        self.info_fault = s.info["fault"]
        self.O = self.layout.obs_ints
        T = cfg["T"]
        S = 2 * N
        self.bufs = [dict(
            obs=torch.zeros((T, S, self.O), dtype=torch.int32).pin_memory(),
            mask=torch.zeros((T, S, s.actions), dtype=torch.uint8).pin_memory(),
            act=torch.zeros((T, S), dtype=torch.int64), logp=torch.zeros((T, S)), val=torch.zeros((T, S)),
            rew=torch.zeros((T, S)), done=torch.zeros((T, S)), valid=torch.zeros((T, S)),
        ) for _ in range(2 if cfg.get("async_rollout") else 1)]
        self.actor = HogNet(self.layout).to(self.dev).eval()
        self.actor.load_state_dict(self.net.state_dict())
        self.roll_stream = torch.cuda.Stream()
        # which (env, seat) the learner controls
        learner = np.ones((N, 2), dtype=bool)
        for i in range(N - cfg["pool_envs"], N):
            learner[i, 1 - (i % 2)] = False
        self.learner = learner.reshape(-1)
        self.opp_idx = np.nonzero(~self.learner)[0]
        self.pool_env0 = N - cfg["pool_envs"]
        for k in range(cfg["opp_slots"]):
            self._refresh_slot(k)
        self.env_opp = np.full(N, -2)
        for i in range(self.pool_env0, N):
            self._assign(i)
        self.stage_obs = torch.zeros((S, self.O), dtype=torch.int32).pin_memory()
        self.stage_mask = torch.zeros((S, s.actions), dtype=torch.uint8).pin_memory()
        P = len(self.opp_idx)
        self.g_main = GraphPolicy(self.actor, S, self.O, s.actions, self.dev)
        self.g_opp = [GraphPolicy(n, P, self.O, s.actions, self.dev) for n in self.opp_nets]
        self.stage_opp_obs = torch.zeros((P, self.O), dtype=torch.int32).pin_memory()
        self.stage_opp_mask = torch.zeros((P, s.actions), dtype=torch.uint8).pin_memory()
        seeds = list(range(cfg["seed"] * 100000, cfg["seed"] * 100000 + N))
        self.vec.reset(seeds, DECK, DECK)
        self.prev_towers = self._tower_frac()
        self.prev_phi = self._material()
        self.prev_tick = self.vec.infos[:, self.info_tick].copy()
        self.after_done = np.zeros(N, dtype=bool)
        self.log = open(self.dir / "log.jsonl", "a")
        self.ep_stats: list[dict] = []
        self.cur_plays = np.zeros((N, 2))

    # ---------------------------------------------------------------- persistence
    def save(self, path: Path):
        torch.save(dict(net=self.net.state_dict(), optim=self.optim.state_dict(), scaler=self.scaler.state_dict(),
                        sim_ticks=self.sim_ticks, updates=self.updates, pool=self.pool, cfg=self.cfg,
                        wall_s=self.wall_s), path)

    def load(self, path: Path):
        ck = torch.load(path, map_location=self.dev, weights_only=False)
        self.net.load_state_dict(ck["net"])
        self.optim.load_state_dict(ck["optim"])
        self.scaler.load_state_dict(ck["scaler"])
        self.sim_ticks = ck["sim_ticks"]
        self.updates = ck["updates"]
        self.pool = ck["pool"]
        self.wall_s = ck.get("wall_s", None)
        if self.wall_s is None:  # older checkpoint: rebuild from the log's per-update times
            self.wall_s = self._wall_from_log()
        print(f"resumed at update {self.updates}, {self.sim_hours():.1f} sim hours, {self.wall_s / 3600:.2f} wall hours", flush=True)

    def _wall_from_log(self):
        seen = {}
        p = self.dir / "log.jsonl"
        if p.exists():
            for line in open(p):
                r = json.loads(line)
                if r["update"] <= self.updates:
                    seen[r["update"]] = r["t_roll"] + r["t_learn"]
        return float(sum(seen.values()))

    def sim_hours(self):
        return self.sim_ticks / 20.0 / 3600.0

    # ---------------------------------------------------------------- env helpers
    def _tower_frac(self):
        hp = self.vec.observations[:, :, self.i_tower_hp].astype(np.float32)  # N,2,6
        mx = np.maximum(self.vec.observations[:, :, self.i_tower_max].astype(np.float32), 1.0)
        return hp / mx  # N,2,6 : own king, own L, own R, enemy king, enemy L, enemy R

    def _material(self):
        """Elixir plus board value (each unit's card cost x hp fraction), own minus enemy: N,2."""
        if not hasattr(self, "_val_table"):
            names = self.vec.metadata["vocabulary"]["names"]
            cost = dict(HogRider=4, Musketeer=4, IceGolemite=2, IceSpirits=1, Skeleton=1 / 3, Cannon=3)
            self._val_table = np.zeros(len(names) + 1, dtype=np.float32)
            for i, n in enumerate(names):
                self._val_table[i] = cost.get(n, 0.0)
            F = {f: i for i, f in enumerate(self.vec.metadata["schema"]["entity_fields"])}
            self._ef = (F["row"], F["kind"], F["side"], F["hp"], F["max_hp"])
            hf = self.vec.metadata["schema"]["header_fields"]
            self._i_el = (hf.index("elixir"), hf.index("enemy_elixir"))
            self._H = int(self.vec.metadata["schema"]["header_ints"])
            self._EI = int(self.vec.metadata["schema"]["entity_ints"])
        o = self.vec.observations
        N = o.shape[0]
        E = o[:, :, self._H:].reshape(N, 2, -1, self._EI)
        fr, fk, fs, fh, fm = self._ef
        row = np.clip(E[..., fr], 0, len(self._val_table) - 1)
        v = self._val_table[row] * (E[..., fk] == 1) * (E[..., fh] / np.maximum(E[..., fm], 1))
        own = (v * (E[..., fs] == 0)).sum(-1)
        enemy = (v * (E[..., fs] == 1)).sum(-1)
        el = o[:, :, self._i_el[0]] / 10000.0
        eel = o[:, :, self._i_el[1]] / 10000.0
        return (el + own - eel - enemy).astype(np.float32)

    def _refresh_slot(self, k):
        if not self.pool:
            self.opp_nets[k].load_state_dict(self.net.state_dict())
            self.opp_names[k] = f"cur{self.updates}"
            return
        n = len(self.pool)
        w = np.array([0.5 + i / n for i in range(n)])  # favour recent snapshots
        j = int(self.rng.choice(n, p=w / w.sum()))
        self.opp_nets[k].load_state_dict(torch.load(self.pool[j], map_location=self.dev))
        self.opp_names[k] = Path(self.pool[j]).stem

    def _assign(self, i):
        if self.rng.random() < self.cfg["p_bot"]:
            self.env_opp[i] = -1
        else:
            self.env_opp[i] = int(self.rng.integers(len(self.opp_nets)))

    def _opp_name(self, i):
        k = self.env_opp[i]
        return "bot" if k == -1 else self.opp_names[k]

    # ---------------------------------------------------------------- rollout
    @torch.no_grad()
    def sync_actor(self):
        with torch.no_grad():
            for pa, pn in zip(self.actor.parameters(), self.net.parameters()):
                pa.copy_(pn)
        torch.cuda.synchronize()

    def rollout(self, bi=0):
        with torch.cuda.stream(self.roll_stream):
            out = self._rollout(self.bufs[bi])
        self.roll_stream.synchronize()
        return out

    def _rollout(self, B):
        cfg = self.cfg
        N, T = self.N, cfg["T"]
        S = 2 * N
        if self.updates % cfg["slot_refresh_every"] == 0:
            self._refresh_slot((self.updates // cfg["slot_refresh_every"]) % len(self.opp_nets))
        opp_kind = ",".join(self.opp_names)
        vec = self.vec
        obs_np = vec.observations.reshape(S, -1)
        mask_np = vec.masks.reshape(S, -1)
        so = self.stage_obs.numpy()
        sm = self.stage_mask.numpy()
        opp_idx = self.opp_idx
        ticks_before = self.sim_ticks
        tm = dict(fwd=0.0, opp=0.0, bot=0.0, step=0.0, post=0.0)
        for t in range(T):
            t_a = time.time()
            np.copyto(so, obs_np[:, : self.O])
            np.copyto(sm, mask_np)
            np.copyto(self.stage_opp_obs.numpy(), so[opp_idx])
            np.copyto(self.stage_opp_mask.numpy(), sm[opp_idx])
            act, logp, value = self.g_main(self.stage_obs, self.stage_mask)
            act = act.clone()
            eo = self.env_opp[opp_idx // 2]
            for k in range(len(self.opp_nets)):
                sel = np.nonzero(eo == k)[0]
                if len(sel):
                    a2, _, _ = self.g_opp[k](self.stage_opp_obs, self.stage_opp_mask)
                    st = torch.from_numpy(sel).to(self.dev)
                    act[torch.from_numpy(opp_idx[sel]).to(self.dev)] = a2[st]
            act_np = act.cpu().numpy()
            logp = logp.cpu()
            value = value.cpu()
            t_b = time.time()
            t_c = time.time()
            sel = opp_idx[eo == -1]
            if len(sel):
                full_obs = vec.observations.reshape(S, -1)
                for k in sel:
                    act_np[k] = self.bot(full_obs[k], mask_np[k], self.rng)
            B["obs"][t].copy_(self.stage_obs)
            B["mask"][t].copy_(self.stage_mask)
            B["act"][t] = torch.from_numpy(act_np)
            B["logp"][t] = logp
            B["val"][t] = value
            valid = np.repeat(~self.after_done, 2) & self.learner
            B["valid"][t] = torch.from_numpy(valid.astype(np.float32))
            plays = (act_np.reshape(N, 2) > 0) & ~self.after_done[:, None]
            self.cur_plays += plays
            t_d = time.time()
            vec.actions[:] = act_np.reshape(N, 2)
            vec.step()
            t_e = time.time()
            # ---- rewards
            info = vec.infos
            reset = info[:, self.info_reset] == 1
            dones = vec.dones.astype(bool)
            tick = info[:, self.info_tick]
            dt = np.where(reset, tick, tick - self.prev_tick)
            self.sim_ticks += int(np.clip(dt, 0, None).sum())
            self.prev_tick = tick.copy()
            towers = self._tower_frac()
            d = self.prev_towers - towers  # damage taken per tower (positive), N,2,6
            dealt = d[:, :, 3:].sum(-1)
            taken = d[:, :, :3].sum(-1)
            shaped = cfg["shape_tower"] * (dealt - taken)
            if cfg.get("shape_trade", 0.0):
                phi = self._material()
                shaped += cfg["shape_trade"] * (phi - self.prev_phi)
                self.prev_phi = phi
            shaped[reset] = 0.0
            full = vec.observations[:, :, self.i_elixir] >= 100000
            shaped -= cfg["leak_penalty"] * full
            rew = vec.rewards.astype(np.float32) + shaped
            rew[self.after_done] = 0.0
            self.prev_towers = towers
            B["rew"][t] = torch.from_numpy(rew.reshape(-1))
            B["done"][t] = torch.from_numpy(np.repeat(dones, 2).astype(np.float32))
            for i in np.nonzero(dones)[0]:
                winner = int(info[i, self.info_winner])
                learner_seat = -1 if i < N - cfg["pool_envs"] else i % 2
                self.ep_stats.append(dict(
                    winner=winner, tick=int(tick[i]), trunc=int(info[i, self.info_trunc]),
                    fault=int(info[i, self.info_fault]), learner_seat=learner_seat,
                    opp=self._opp_name(i) if learner_seat >= 0 else "self",
                    plays=float(self.cur_plays[i].mean()),
                    crowns=(int(info[i, 3]), int(info[i, 4])),
                ))
                self.cur_plays[i] = 0
                if learner_seat >= 0:
                    self._assign(i)
            self.after_done = dones.copy()
            t_f = time.time()
            tm["fwd"] += t_b - t_a
            tm["opp"] += t_c - t_b
            tm["bot"] += t_d - t_c
            tm["step"] += t_e - t_d
            tm["post"] += t_f - t_e
        self.roll_times = {k: round(v, 2) for k, v in tm.items()}
        # bootstrap value
        np.copyto(so, obs_np[:, : self.O])
        np.copyto(sm, mask_np)
        _, _, last_val = self.g_main(self.stage_obs, self.stage_mask)
        B["last_val"] = last_val.float().cpu()
        B["roll_times"] = self.roll_times
        return opp_kind, self.sim_ticks - ticks_before

    # ---------------------------------------------------------------- learning
    def gae(self, B):
        cfg = self.cfg
        T = cfg["T"]
        adv = torch.zeros_like(B["rew"])
        last = torch.zeros(B["rew"].shape[1])
        next_val = B["last_val"]
        for t in reversed(range(T)):
            nonterm = 1.0 - B["done"][t]
            delta = B["rew"][t] + cfg["gamma"] * next_val * nonterm - B["val"][t]
            last = delta + cfg["gamma"] * cfg["lam"] * nonterm * last
            adv[t] = last
            next_val = B["val"][t]
        ret = adv + B["val"]
        return adv, ret

    def learn(self, bi=0):
        cfg = self.cfg
        B = self.bufs[bi]
        adv, ret = self.gae(B)
        valid = B["valid"].reshape(-1) > 0
        idx_all = torch.nonzero(valid).squeeze(1)
        obs = B["obs"].reshape(-1, self.O)
        mask = B["mask"].reshape(-1, B["mask"].shape[-1])
        act = B["act"].reshape(-1)
        old_logp = B["logp"].reshape(-1)
        old_val = B["val"].reshape(-1)
        adv = adv.reshape(-1)
        ret = ret.reshape(-1)
        self.net.train()
        mb = cfg["minibatch"]
        stats = dict(pg=0.0, vf=0.0, ent_f=0.0, ent_t=0.0, ent_c=0.0, kl=0.0, clipfrac=0.0, n=0)
        for _ in range(cfg["epochs"]):
            perm = idx_all[torch.randperm(len(idx_all))]
            for s in range(0, len(perm) - mb + 1, mb):
                b = perm[s:s + mb]
                o = obs[b].to(self.dev, non_blocking=True)
                m = mask[b].to(self.dev, non_blocking=True)
                a = act[b].to(self.dev)
                olp = old_logp[b].to(self.dev)
                ov = old_val[b].to(self.dev)
                ad = adv[b].to(self.dev)
                rt = ret[b].to(self.dev)
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                if cfg.get("mirror_aug"):
                    # the left-right mirror of each sample: same advantage, return and behaviour
                    # log-prob (the probability the action was actually drawn with)
                    o = torch.cat([o, self.mirror.obs(o)])
                    m = torch.cat([m, self.mirror.mask(m)])
                    a = torch.cat([a, self.mirror.action(a)])
                    olp, ov, ad, rt = (torch.cat([x, x]) for x in (olp, ov, ad, rt))
                with torch.autocast("cuda", enabled=False):
                    first, tiles, value = self.net(o, m)
                logp, ent_f, ent_t = dist_logp_entropy(first, tiles, a)
                lf = first[:, 1:]
                legal = lf > -1e8
                lpc = torch.log_softmax(lf.masked_fill(~legal, -1e9), -1)
                ent_c = -(lpc.exp() * lpc).masked_fill(~legal, 0.0).sum(1) * legal.any(1)
                ratio = torch.exp(logp - olp)
                obj = torch.min(ratio * ad, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * ad)
                # dual clip: a negative advantage never weighs more than dual_clip times itself (a
                # mirrored sample's ratio is unbounded when the policy is not yet symmetric)
                obj = torch.where(ad < 0, torch.max(obj, cfg.get("dual_clip", 3.0) * ad), obj)
                pg = -obj.mean()
                v_clip = ov + torch.clamp(value - ov, -0.2, 0.2)
                vf = 0.5 * torch.max((value - rt) ** 2, (v_clip - rt) ** 2).mean()
                loss = pg + cfg["vf_coef"] * vf - cfg["ent_first"] * ent_f.mean() - cfg["ent_tile"] * ent_t.mean() \
                    - cfg.get("ent_card", 0.0) * ent_c.mean()
                self.optim.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optim)
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg["max_grad"])
                self.scaler.step(self.optim)
                self.scaler.update()
                with torch.no_grad():
                    stats["pg"] += pg.item()
                    stats["vf"] += vf.item()
                    stats["ent_f"] += ent_f.mean().item()
                    stats["ent_t"] += ent_t.mean().item()
                    stats["ent_c"] += ent_c.mean().item()
                    h = len(b)  # the original samples (the mirrored half follows them)
                    stats["kl"] += (olp[:h] - logp[:h]).mean().item()
                    stats["clipfrac"] += ((ratio[:h] - 1).abs() > cfg["clip"]).float().mean().item()
                    stats["kl_mirror"] = stats.get("kl_mirror", 0.0) + (olp[h:] - logp[h:]).mean().item() if len(olp) > h else 0.0
                    stats["n"] += 1
        n = max(stats.pop("n"), 1)
        out = {k: v / n for k, v in stats.items()}
        out["samples"] = int(len(idx_all))
        out["ret_mean"] = float(ret[valid].mean())
        out["adv_std"] = float(adv[valid].std())
        return out

    # ---------------------------------------------------------------- loop
    def summarize_eps(self):
        eps = self.ep_stats
        self.ep_stats = []
        out = dict(episodes=len(eps))
        if not eps:
            return out
        out["ep_len_s"] = float(np.mean([e["tick"] for e in eps])) / 20.0
        out["plays_per_ep"] = float(np.mean([e["plays"] for e in eps]))
        out["trunc"] = int(sum(e["trunc"] for e in eps))
        out["faults"] = int(sum(1 for e in eps if e["fault"]))
        sp = [e for e in eps if e["learner_seat"] < 0]
        if sp:
            out["self_draw"] = float(np.mean([e["winner"] == 2 for e in sp]))
            out["self_crowns"] = float(np.mean([sum(e["crowns"]) for e in sp]))
        for kind in ("bot", "pool"):
            es = [e for e in eps if e["learner_seat"] >= 0 and ((e["opp"] == "bot") == (kind == "bot"))]
            if es:
                w = sum(e["winner"] == e["learner_seat"] for e in es)
                l_ = sum(e["winner"] == 1 - e["learner_seat"] for e in es)
                out[f"{kind}_n"] = len(es)
                out[f"{kind}_win"] = w / len(es)
                out[f"{kind}_loss"] = l_ / len(es)
        return out

    def train(self, stop_hours: float | None):
        cfg = self.cfg
        target = next_checkin(self.sim_hours())
        if stop_hours is not None:
            target = min(target, stop_hours)
        print(f"training until {target} sim hours (now {self.sim_hours():.1f})", flush=True)
        t0 = time.time()
        asyn = bool(cfg.get("async_rollout"))
        cur = 0
        if asyn:
            self.sync_actor()
            pending = self.rollout(cur)
        while self.sim_hours() < target:
            ts = time.time()
            if asyn:
                opp_kind, dticks = pending
                roll_times = self.bufs[cur]["roll_times"]
                self.sync_actor()
                box = {}

                def work(bi=1 - cur):
                    try:
                        box["out"] = self.rollout(bi)
                    except BaseException as ex:  # noqa: BLE001
                        box["err"] = ex

                th = threading.Thread(target=work)
                th.start()
                st = self.learn(cur)
                tr = time.time()
                th.join()
                if "err" in box:
                    raise box["err"]
                pending = box["out"]
                cur = 1 - cur
                tl = time.time()
            else:
                self.sync_actor()
                opp_kind, dticks = self.rollout(0)
                tr = time.time()
                st = self.learn(0)
                tl = time.time()
                roll_times = self.bufs[0]["roll_times"]
            self.updates += 1
            self.wall_s += tl - ts
            ep = self.summarize_eps()
            rec = dict(update=self.updates, sim_h=round(self.sim_hours(), 2), wall_h=round(self.wall_s / 3600, 3), opp=opp_kind,
                       t_roll=round(tr - ts, 2), t_learn=round(tl - tr, 2),
                       sim_h_per_wall_h=round(dticks / 72000.0 / max(tl - ts, 1e-6) * 3600, 1), tm=roll_times, **st, **ep)
            self.log.write(json.dumps(rec) + "\n")
            self.log.flush()
            if self.updates % 5 == 0 or self.updates < 5:
                print(json.dumps(rec), flush=True)
            if self.updates % cfg["snapshot_every"] == 0:
                p = self.dir / "pool" / f"u{self.updates:06d}.pt"
                torch.save(self.net.state_dict(), p)
                self.pool.append(str(p))
                if len(self.pool) > cfg["pool_size"]:
                    # keep the oldest few for diversity, drop from the middle
                    self.pool.pop(len(self.pool) // 3)
            if self.updates % cfg["ckpt_every"] == 0:
                self.save(self.dir / "latest.pt")
        self.save(self.dir / "latest.pt")
        h = self.sim_hours()
        if h >= next_checkin(h - 1e-6) - 1e-6 or any(abs(h - c) < 50 for c in CHECKINS):
            pass
        self.save(self.dir / f"checkin_{int(round(target))}.pt")
        print(f"stopped at {h:.1f} sim hours, {self.wall_s / 3600:.2f} training wall hours (this session {time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--stop-hours", type=float, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides (json values)")
    ap.add_argument("--init", default=None,
                    help="a new run starts from this checkpoint's network weights (fresh optimizer, empty pool, "
                         "counters at 0); the weights must use this setup's card ids (see hog/remap_vocab.py)")
    args = ap.parse_args()
    if args.init and args.resume:
        ap.error("--init starts a new run; --resume continues one")
    cfg = dict(DEFAULT)
    run_dir = RUNS / args.run
    saved = run_dir / "config.json"
    if args.resume and saved.exists():
        cfg.update(json.loads(saved.read_text()))
    if args.config:
        cfg.update(json.loads(Path(args.config).read_text()))
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    run_dir.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(cfg, indent=1))
    print(json.dumps(cfg), flush=True)
    tr = Trainer(args.run, cfg, args.resume)
    if args.init:
        ck = torch.load(args.init, map_location=tr.dev, weights_only=False)
        tr.net.load_state_dict(ck["net"] if "net" in ck else ck)  # fails loudly if the card ids' count differs
        print(f"initialised from {args.init}", flush=True)
    tr.train(args.stop_hours)


if __name__ == "__main__":
    main()
