# SemanticControlKnob

![pic](pic.png)

One knob for how different a passage's tokens are from each other inside a frozen Qwen. The words never change.

**Paper:** [PAPER.md](PAPER.md) ([PDF](paper.pdf)): *One note and a choir*. Follows [Another](https://github.com/anttiluode/Another), the context lens.

```
beta = 0     every passage token points the same way (the lens "zoom all")
beta = 1     Qwen untouched
beta > 1     differences sharpened
```

`sealed` closes the leak found in the lens: the question and answer can no longer read the clean passage below the lens layer, so what they know of it comes through the edit.

## Run

Same environment as Another (PyTorch, Transformers with Qwen3, default `Qwen/Qwen3-1.7B`).

```bat
python3.13 knob.py
```

opens a local page with the slider, layer, window, sealed and random-control switches.

```bat
python3.13 -u knob.py order
python3.13 -u knob.py swap
python3.13 -u knob.py sweep --layer 14
python3.13 -u knob.py sweep --layer 19
python3.13 -u knob.py notes --dtype float32
python3.13 -u knob.py beta --dtype float32
python3.13 -u knob.py swap --dtype float32
python3.13 -m unittest -v test_knob
```

| command | asks |
|---|---|
| `order` | does the knot survive the collapse better if it comes first? |
| `swap` | can one vector tell "the dog chased the cat" from "the cat chased the dog", and does Qwen use it? |
| `sweep` | what each beta retells, open and sealed, knob and random control |
| `notes` | sealed: cut the passage into 1, 2, 4 ... notes; when does who-did-what come back? |
| `beta` | sealed: the who-did-what score from beta 0 to 3, with random control |

Each writes `runs/<time>-<name>/report.md` and `results.json`. Push them and they can be read.

## Results so far (Qwen3-1.7B)

Who did what, share correct (chance 0.50), *event first / event last*:

| lens layer | sealed, no lens | one note, open | one note, sealed |
|---|---|---|---|
| 7 | 0.96 / 1.00 | 0.50 / 0.50 | 0.50 / 0.50 |
| 11 | 0.96 / 0.96 | 0.54 / 0.50 | 0.50 / 0.50 |
| 19 | 0.38 / 0.75 | 0.92 / 0.92 | 0.50 / 0.50 |

- At layers 7 and 11, one note cannot say who did what, although the sealed model itself can.
- The layer-19 recovery in the open lens came through the clean passage below the lens.
- From layer 19 up, the sealed model mostly fails even without a lens, so late notes are not tested.
- The note keeps a faint trace of role order (about 0.1 log-odds against 20 clean), to be remeasured in float32.

`notes` and `beta` have not been run on Qwen yet. The `order` run in `runs/` used the earlier knot passages, which differed in wording; run it again for the matched pair. Details in [PAPER.md](PAPER.md), section 7.

As a check, `notes` with 1 note should reproduce the "sealed note" rows of `swap`.

Passages for the page and the commands must fit in one context; there is no chunking and no cache, so very long texts are slow.

Built with Claude. MIT.
