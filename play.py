"""Plays the released ONNX model in crforge, against itself or crforge's scripted bot.

  python play.py --install CRFORGE/env/build/install/env --tables TABLES/17.456.261210 --opponent bot

crforge is not part of this repository: see "Running it" in README.md. ``Policy`` is all an
evaluator needs: observations and masks in, flat crforge actions out.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
HOG26 = ["HogRider", "Musketeer", "IceGolemite", "IceSpirits", "Skeletons", "Cannon", "Fireball", "Log"]
HAND, TILES = 4, 32 * 18


class Policy:
    """The model. Its outputs already carry the sampling noise, so the argmax is a draw from the policy."""

    def __init__(self, path: str | Path, threads: int = 1):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        # the crforge metadata the model reads: observation schema and card ids
        self.metadata = self.session.get_modelmeta().custom_metadata_map["crforge.metadata"]

    def act(self, observations: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """(B, 7024) int32 and (B, 2307) bool -> (B,) actions: 0 waits, 1 + slot*576 + row*18 + col
        plays a hand card, 2305 and 2306 use an ability."""
        first, tiles, _ = self.session.run(
            None, {"observations": np.asarray(observations, np.int32), "masks": np.asarray(masks, bool)})
        choice = first.argmax(-1)
        slot = np.clip(choice - 1, 0, HAND - 1)
        tile = tiles[np.arange(len(choice)), slot].argmax(-1)
        play = 1 + slot * TILES + tile
        ability = 1 + HAND * TILES + (choice - HAND - 1)
        return np.where(choice == 0, 0, np.where(choice <= HAND, play, ability)).astype(np.int32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", required=True, help="crforge's env distribution (:env:installDist)")
    ap.add_argument("--tables", required=True, help="the 17.456.261210 game tables folder")
    ap.add_argument("--model", default=str(HERE / "weights" / "hog26_23000h.onnx"))
    ap.add_argument("--opponent", choices=("self", "bot"), default="bot")
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--deck", default=",".join(HOG26), help="the model's deck, eight crforge card names")
    ap.add_argument("--opponent-deck", default=",".join(HOG26))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    from crforge_env import LadderConfig, ScriptedBot, VectorBattle

    n = a.games
    policy = Policy(a.model, threads=4)
    vec = VectorBattle(n, 4, install=a.install, tables=a.tables,
                       config=LadderConfig(decision_ticks=5, level=11, tower_level=11))
    vec.check_metadata(policy.metadata)  # refuses tables whose card ids the model would misread
    vec.set_autoreset(True)  # a finished battle restarts and is ignored
    mine, theirs = a.deck.split(","), a.opponent_deck.split(",")
    seat = np.arange(n) % 2  # the model's seat alternates
    vec.reset([a.seed + i for i in range(n)],
              [mine if s == 0 else theirs for s in seat], [theirs if s == 0 else mine for s in seat])
    bot = ScriptedBot() if a.opponent == "bot" else None
    if bot:
        bot.bind(vec)
    names = list(vec.metadata["schema"]["info_fields"])
    col = {k: names.index(k) for k in ("winner", "fault", "illegal_0", "illegal_1", "tick")}
    over, result, env, t0 = np.zeros(n, bool), np.full(n, -1), np.arange(n), time.time()
    illegal = faults = 0
    rng = np.random.default_rng(a.seed)
    while not over.all():
        obs, masks = vec.observations.reshape(2 * n, -1), vec.masks.reshape(2 * n, -1)
        actions = policy.act(obs, masks).reshape(n, 2)
        allowed = np.take_along_axis(vec.masks, actions[..., None].astype(int), -1)[..., 0] != 0
        illegal += int((~allowed[~over]).sum())
        if bot:
            for i in env[~over]:
                s = 1 - seat[i]
                actions[i, s] = bot(vec.observations[i, s], vec.masks[i, s], rng)
        actions[over] = 0
        vec.actions[:] = actions
        vec.step()
        ended = vec.dones.astype(bool) & ~over
        result[ended] = vec.infos[ended, col["winner"]]
        faults += int((vec.infos[ended, col["fault"]] != 0).sum())
        over |= ended
    won, lost = int((result == seat).sum()), int((result == 1 - seat).sum())
    print(f"{n} games vs {a.opponent}: {won} won, {lost} lost, {n - won - lost} drawn or cut short; "
          f"{illegal} illegal choices, {faults} faults, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
