# Hog 2.6 PPO (23,000 h)

A small neural network that plays Hog 2.6 in the Clash Royale simulator
[crforge](https://github.com/voonhous/crforge): Hog Rider, Musketeer, Ice Golem, Ice Spirits,
Skeletons, Cannon, Fireball, The Log. No evolutions, no heroes.

It learned from scratch by self-play on one laptop GPU (GTX 1650), with no human games and no
imitation learning. **It has only ever played Hog 2.6 against Hog 2.6.** It runs with any deck and
against any deck, but everything outside the mirror is new to it.

| | |
|---|---|
| Weights | `weights/hog26_23000h.onnx` (ready to run), `weights/hog26_23000h.pt` (PyTorch) |
| Size | 2.1 million parameters, 8.7 MB |
| Speed | about 1.4 ms per decision on one laptop CPU thread; no GPU needed |
| Made for | crforge `983fe22`, game data 17.456.261210, observation schema 4, level 11, a decision every 5 ticks |
| Memory | none: each decision reads one observation (which includes the opponent's last 8 plays) |

## For evaluators

`Policy` in [play.py](play.py) is the whole interface, and needs only `numpy` and `onnxruntime`:

```python
from play import Policy
policy = Policy("weights/hog26_23000h.onnx")
actions = policy.act(observations, masks)   # (B, 7024) int32, (B, 2307) bool -> (B,) int32
```

- **Inputs:** `observations` int32 (B, 7024) and `masks` bool (B, 2307), as crforge's env gives them.
- **Outputs:** `first_logp` (B, 7): wait, hand slots 0-3, abilities 0-1. `tile_logp` (B, 4, 576): each
  slot's tile, `row * 18 + col`. `value` (B,).
- **Action:** take the argmax of `first_logp`, then of that slot's `tile_logp` row. 0 waits,
  `1 + slot * 576 + tile` plays a card, 2305 and 2306 use an ability.
- **Sampling is already inside.** The graph adds Gumbel noise, so the argmax is a draw from the policy.
  Don't sample again. Two calls on the same input can differ, and there is no seed to set.
- **No state** to keep or reset between battles.
- **Card ids:** the model reads crforge's ids for data 17.456.261210. With another data version it
  would misread cards; see [docs/CRFORGE_VERSIONS.md](docs/CRFORGE_VERSIONS.md). The ONNX file's
  metadata (`crforge.metadata`) holds the card list it expects, for `VectorBattle.check_metadata`.

## Running it

crforge and the game tables are not included. Get crforge at the commit above, then follow its
[game tables guide](https://github.com/voonhous/crforge/blob/983fe22/docs/game-tables.md) to build the
tables and run `:env:installDist`. With Java 21 and Python 3.10 or later:

```bash
pip install -r requirements.txt
pip install -e <crforge>/python
python play.py --install <crforge>/env/build/install/env --tables <tables>/17.456.261210 --opponent bot
```

`--opponent self` plays the mirror against itself; `--deck` and `--opponent-deck` take eight crforge
card names.

## Results

On the setup above, Hog 2.6 mirror, seats alternating:

| Opponent | Battles | Won | Lost | Drawn |
|---|---|---|---|---|
| crforge's scripted bot | 128 | 128 | 0 | 0 |
| This model at 22,287 h | 192 | 114 | 76 | 2 |
| This model at 19,000 h | 192 | 107 | 85 | 0 |

These opponents are weak or related to it, so they say little about its strength against other bots.
Earlier versions also lost all four recorded games against a human.

As a check that it copes with other decks, it played 57 battles with 19 different decks, including
evolution and hero slots, without an illegal move. That says nothing about how well it plays them.

## How it was made

- [docs/TRAINING.md](docs/TRAINING.md): the network, rewards, settings, what changed along the way,
  and what didn't work.
- [docs/CRFORGE_VERSIONS.md](docs/CRFORGE_VERSIONS.md): training ran on an older crforge, data version
  and card level; how the model was moved to this one.
- [docs/training_log.csv](docs/training_log.csv): training statistics, averaged over every 40 updates.
- [hog/](hog): the training, evaluation and export code.

The code was written with Claude Code (Anthropic), which also ran the training and its check-ins,
directed by the author.

## License

Apache-2.0, for this repository's code and weights. crforge is a separate project by voonhous, also
Apache-2.0.

Clash Royale is a trademark of Supercell. This is an unofficial research project, not affiliated with
or endorsed by Supercell. It is for the simulator only; don't use it in the real game.
