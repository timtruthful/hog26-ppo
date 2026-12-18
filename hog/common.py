"""Where crforge is, the deck, and how the environments are built.

crforge and its game tables are not in this repository. By default they are looked for beside this
folder's parent (the repository root); set CRFORGE_ROOT to keep them elsewhere:

  crforge/            voonhous/crforge at 4256de79, with :env:installDist run      (the training setup)
  crforge-tb/         voonhous/crforge at 983fe22, with :env:installDist run      (TowerBench's setup)
  .crforge/tables/    16.635.3/ and 17.456.261210/, built by crforge's :tables:gameTables

CRFORGE_TARGET=towerbench selects TowerBench's setup; unset, the one the model was trained on.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(os.environ.get("CRFORGE_ROOT", ROOT))
RUNS = ROOT / "runs"

TOWERBENCH = os.environ.get("CRFORGE_TARGET", "") == "towerbench"
CRFORGE = BASE / ("crforge-tb" if TOWERBENCH else "crforge")
INSTALL = CRFORGE / "env" / "build" / "install" / "env"
TABLES = BASE / ".crforge" / "tables" / ("17.456.261210" if TOWERBENCH else "16.635.3")
sys.path.insert(0, str(CRFORGE / "python"))

DECK = ["HogRider", "Musketeer", "IceGolemite", "IceSpirits", "Skeletons", "Cannon", "Fireball", "Log"]
LEVEL = 11 if TOWERBENCH else 16
DECISION_TICKS = 5 if TOWERBENCH else 10
MAX_ENTITIES = 48  # entity rows the model reads (of 200); towers and characters come first


def make_vector(count: int, threads: int, *, seed_low: int = 1_000_000, seed_high: int = 2_000_000_000):
    from crforge_env import LadderConfig, VectorBattle

    cfg = LadderConfig(decision_ticks=DECISION_TICKS, level=LEVEL, tower_level=LEVEL)
    vec = VectorBattle(count, threads, install=INSTALL, tables=TABLES, config=cfg,
                       jvm_args=["-Xmx3g", "-XX:+UseParallelGC"])
    vec.set_autoreset_seeds(seed_low, seed_high)
    return vec
