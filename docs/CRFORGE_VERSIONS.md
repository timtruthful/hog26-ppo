# Moving the model between crforge versions

| | Trained on | Released for |
|---|---|---|
| crforge | a personal fork of voonhous/crforge `4256de79` | voonhous/crforge `983fe22` |
| Game data | 16.635.3 | 17.456.261210 |
| Card and tower level | 16 | 11 |
| Decision every | 10 ticks | 5 ticks |
| Observation and actions | schema 4: 7,024 integers, 2,307 actions | the same |

The fork mostly adds hooks for drawing battles, plus a fix for a card that isn't in this deck. Plain `4256de79`
should play the same, but that wasn't checked.

The weights have had no training on the new setup. Only their card ids were converted.

## Card ids

crforge numbers cards, units, projectiles and buffs by their place in a sorted list of the game data's names.
New data adds names and shifts the rest: 1,452 of 1,466 ids moved, Hog Rider from 727 to 830. An
unconverted model reads the wrong cards.

Only the network's two embedding tables use these ids. [hog/remap_vocab.py](../hog/remap_vocab.py) moves each
learned row to the same name's new id. 1,421 of 1,466 card names and 242 of 265 buff names carried over. The
missing ones are mostly event-mode variants, and none is a card in this deck. Names new to 17.456 start untrained.

Tested with the 19,000 h weights on the new setup, against crforge's scripted bot:

| Weights | Won |
|---|---|
| Converted | 128 of 128 |
| Not converted | 0 of 64 |

## Deciding twice as often

With the 23,000 h weights on the new setup, one side decided every 5 ticks and the other only every 10, as in
training. The faster side won 133 of 288, so there is no clear difference.

## Converting a checkpoint yourself

Each metadata file comes from `VectorBattle.write_metadata` on that version of crforge.

```bash
python hog/remap_vocab.py OLD.pt OLD_METADATA.json NEW_METADATA.json NEW.pt
CRFORGE_TARGET=towerbench python hog/export_onnx.py --ckpt NEW.pt --metadata NEW_METADATA.json --out NEW.onnx
```

`CRFORGE_TARGET=towerbench` makes the scripts in `hog/` use the right-hand column of the first table. To continue
training there, start a run from converted weights with `hog/train.py --init NEW.pt`. That path is untested.
