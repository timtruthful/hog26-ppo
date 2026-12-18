# How it was trained

PPO self-play in crforge, on a laptop with an i5-9300H (8 threads), 16 GB of memory and a GTX 1650 (4 GB).

| | |
|---|---|
| Simulated time | 23,002 h in total; about 21,000 h of it led to these weights (see "The taper") |
| Real training time | 23.6 h |
| Battles finished | about 338,000 |
| Learned decisions | about 276 million |
| Speed | about 1,000 simulated hours per real hour |

"Simulated hours" add up the game time of all parallel battles. Training used a
personal fork of crforge [`4256de79`](https://github.com/voonhous/crforge/tree/4256de79) with game data 16.635.3, level 16
cards and towers, and a decision every 10 ticks (half a second). Both sides always played Hog 2.6.

## The network

One feed-forward network, 2.1 million parameters ([hog/model.py](../hog/model.py)). Each decision it reads:

- **The board:** up to 48 units, towers, projectiles and effects, each with its card, position, hit
  points, state and buffs. A small shared network encodes each one; they are also laid on a coarse
  9 x 16 grid read by three convolution layers.
- **The rest:** its hand and next cards, elixir, tower hit points, the clock, plays still on their way,
  the opponent's last 8 plays, the opponent's cards seen so far, and crforge's count of the
  opponent's elixir (worked out from what a player can see).

It then chooses in two steps: wait, play one of four hand cards, or use an ability; and, for a card,
one of 576 tiles. Every tile has its own score. A value output estimates how the battle is going.

It has no memory of its own, so it can't adapt to a habit it notices during a battle.

## Who it played

192 battles ran in parallel: 128 against itself, and 64 against an opponent it wasn't learning from.
About 10% of those 64 were against crforge's scripted bot, the rest against past versions of itself.

The pool of past versions holds 30, with a new one every 25 updates. At first it kept only the oldest
10 and the newest 20, so the middle of training was lost. From 11,000 h the 10 permanent places hold
versions spread over the whole run, check-ins included.

## Rewards

| Reward | Size |
|---|---|
| Win or loss | +1 or -1 |
| Tower damage dealt minus taken | 0.5 for a whole tower's hit points, king towers included |
| Elixir trades: change in (own elixir + own board) - (enemy elixir + enemy board) | 0.025 per elixir |
| Sitting at full elixir | -0.001 per decision |

A unit on the board counts as its elixir cost times the hit points it has left.

## Settings

The full set is in [hog/config.json](../hog/config.json). The main ones at 23,000 h:

| Setting | Value |
|---|---|
| Learning rate | 3e-4 (Adam) |
| Discount, GAE lambda | 0.995, 0.95 |
| Rollout | 128 decisions x 192 battles |
| Minibatch, passes over the data | 2,048 (4,096 with mirrored copies), 1 |
| PPO clip, dual clip | 0.2, 3.0 |
| Entropy bonuses: first choice, tile, card | 0.01, 0.004, 0.035 |

**Mirroring.** The arena is symmetric, so from 7,582 h every sample was also learned flipped left to
right ([hog/mirror.py](../hog/mirror.py)). [hog/mirror_check.py](../hog/mirror_check.py) compares the flip
with the simulator: it matches apart from one-unit rounding and how an idle king tower breaks a tie.

## What happened at each check-in

Training paused at 5,000 h and then every 2,000 h. Win rates below are from 96 to 192 battles in the
training setup, so a few points either way is noise.

| Hours | vs bot | vs the previous check-in | vs 7,000 h | What was seen, what changed |
|---|---|---|---|---|
| 5,000 | 90% | | | Never cast Fireball. Added the elixir-trade reward and the card entropy bonus (0.02); tile entropy 0.002 to 0.004 |
| 7,000 | 99% | 94% | | Log use up, Fireball still 0.2% of plays. Card entropy to 0.035 |
| 7,582 | | | | Mirroring on, with dual clip to keep updates stable |
| 9,000 | 96% | 53% | 53% | Plays both lanes evenly now; before, 60% of Hogs went to one tile. One pass over the data instead of two; learning rate 2.5e-4 to 3e-4 |
| 11,000 | 98% | 97% | 63% | Fireball at 5.6%. Rebuilt the opponent pool |
| 13,000 | 99% | 80% | 70% | No change |
| 15,000 | 100% | 63% | 73% | No change |
| 17,000 | 99% | 69% | 79% | No change |
| 19,000 | 100% | 54% | 77% | Gains flattening. Tried the taper below |
| 21,000 | 99% | 28% | 67% | Much weaker. Went back to the 19,000 h weights and settings |
| 23,000 | 100% | 55% (vs 19,000 h) | 78% | These weights |

### The taper

It is common to remove reward shaping once a behaviour has been learned. At 19,000 h the tower reward was
halved, the elixir-trade reward removed, the card entropy bonus cut to 0.01 and bot battles halved. After 2,000 h the
model won only 28% of its battles against its 19,000 h self, and cast Fireball half as often. All four
changed together, so which one did the harm is unknown. That branch was dropped, which is why about
21,000 of the 23,002 hours count towards these weights.

### Other things that didn't help

- **Half-precision training** was slower than full precision on this GPU.
- **Playing the next battles while learning from the last** was no faster: both compete for the GPU.

## How it plays

In the mirror it defends tightly and wears a tower down. Most self-play battles go to overtime and are decided
by the first tower to fall, after about five minutes. At 23,000 h Fireball was 13.5% of its plays,
almost all on one tile beside an enemy princess tower, so it can be predictable.

## Using the code

Put crforge and its tables where [hog/common.py](../hog/common.py) describes, then:

```bash
python hog/train.py --run NAME --config hog/config.json      # a new run, saved under runs/NAME
python hog/train.py --run NAME --resume                      # continue after a check-in
python hog/report.py NAME 40                                 # training statistics
python hog/evaluate.py --a A.pt --b B.pt --games 192 --sample-tiles    # or --b bot
python hog/card_usage.py A.pt 64                             # which cards it plays
python hog/placements.py A.pt 48                             # where it plays them
```

`hog/config.json` holds the settings at the end of the run, not the ones it started with, so a new run
won't repeat this one exactly.
