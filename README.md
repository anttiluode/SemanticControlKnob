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
python3.13 -m unittest -v test_knob
```

| command | asks |
|---|---|
| `order` | does the knot survive the collapse better if it comes first? |
| `swap` | can one vector tell "the dog chased the cat" from "the cat chased the dog", and does Qwen use it? |
| `sweep` | what each beta retells, open and sealed, knob and random control |

Each writes `runs/<time>-<name>/report.md` and `results.json`. Push them and they can be read.

## Status

Tested on a tiny random Qwen3 only (the build machine could not download Qwen). The tests check the maths, that sealing is exact, and that all commands run. **Nothing here says yet what real Qwen does.** Passages for the page and the commands must fit in one context; there is no chunking and no cache, so very long texts are slow.

Built with Claude. MIT.
