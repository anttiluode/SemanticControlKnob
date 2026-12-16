# SemanticControlKnob

One knob inside a frozen AI model. It makes the parts of what the model is holding (words, or places in a picture)
more alike or more different from each other. Your prompt stays the same, nothing is trained, and in the middle
position the model is untouched.

**Video of me playing with the FLUX version:** https://youtube.com/live/Qd-BHyasUSY

![A Rubik's cube turning into a toy town and back, made with the knob](download.gif)

*Made with the knob: a Rubik's cube turns into a play town and back.*

```
beta = 0     everything points the same way
beta = 1     the model untouched
beta > 1     differences sharpened
```

## Pictures

The same knob in two image models. Each has two lenses: one on the **words** as the model reads your prompt, one on
the **picture** while it is being drawn. The page shows your result beside the untouched one, with the same noise
seed, and the **Animate** panel turns a moving setting into a GIF or MP4.

| program | model | download | model licence |
|---|---|---|---|
| `python flux_knob.py` | [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), newer | about 16 GB | Apache 2.0 |
| `python img_knob.py` | [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo), lighter | several GB | Stability AI non-commercial community licence |

![The text lens in SDXL-Turbo: a small turn of the knob beside the baseline](images/text-lens.jpg)

*SDXL-Turbo, text lens, β = 1.18. Left: through the knob. Right: the baseline. Same seed, same words.*

How it works, what has been seen and what is not yet known: [IMAGE.md](IMAGE.md).

## Getting started

You need Python 3 (used so far with 3.13) and, for the image programs, an NVIDIA card. The author runs them on
an RTX 3060 (12 GB) with 24 GB of RAM on Windows.

```
git clone https://github.com/anttiluode/SemanticControlKnob
cd SemanticControlKnob
```

**Windows with an NVIDIA card:** install the CUDA build of PyTorch first, using the command the selector at
[pytorch.org](https://pytorch.org/get-started/locally/) gives you. Plain `pip install torch` on Windows is CPU only.
Then, on any system:

```
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"     # True means the GPU will be used
```

Then run `python flux_knob.py` or `python img_knob.py` (or `python knob.py` for text). A page opens in your browser and
the model downloads the first time. The pages run on your own machine only (127.0.0.1).

**If something fails**

| message | what to do |
|---|---|
| `process() takes no keyword arguments` while downloading | `python -m pip install -U "brotli>=1.2.0"` |
| downloads stall or fail in the Xet downloader | set the environment variable `HF_HUB_DISABLE_XET=1` and run again |
| no `Flux2KleinPipeline` | `python -m pip install -U diffusers transformers` |
| a warning about symlinks on Windows | harmless |
| the process ends during loading with no message | check free RAM and page file; `flux_knob.py` prints both at start |

## Language

The knob started here, on text, inside Qwen. The words of a passage never change; only how different its tokens are
from each other does. You read what the model retells.

`python knob.py` uses [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (a few GB, Apache 2.0). It also runs
without a GPU, slowly.

![The text page: passage, question, contrast slider, and what Qwen retells](pic.png)

`sealed` closes a leak: the question and answer can no longer read the clean passage below the lens layer, so what
they know of it comes through the edit.

```bat
python knob.py
```

opens a local page with the slider, layer, window, sealed and random-control switches.

```bat
python -u knob.py order
python -u knob.py swap
python -u knob.py sweep --layer 14
python -u knob.py sweep --layer 19
python -u knob.py notes --dtype float32
python -u knob.py beta --dtype float32
python -u knob.py swap --dtype float32
python -u knob.py split --dtype float32
```

| command | asks |
|---|---|
| `order` | does the knot survive the collapse better if it comes first? |
| `swap` | can one vector tell "the dog chased the cat" from "the cat chased the dog", and does Qwen use it? |
| `sweep` | what each beta retells, open and sealed, knob and random control |
| `notes` | sealed: cut the passage into 1, 2, 4 ... notes; when does who-did-what come back? |
| `beta` | sealed: the who-did-what score from beta 0 to 3, random control over 5 draws |
| `split` | sealed: cut the event sentence into two notes; does it matter whether the cut parts the two nouns? |

Each command writes `runs/<time>-<name>/report.md` and `results.json`. Push them and they can be read.

### Results so far (Qwen3-1.7B, sealed, float32)

Who did what, 48 passages, share correct (chance 0.50):

| lens layer | no lens | one note | same size turn, random direction | 8 notes | 16 notes |
|---|---|---|---|---|---|
| 7 | 0.98 | 0.52 | 0.87 | 0.56 | 0.92 |
| 11 | 0.96 | 0.52 | 0.82 | 0.54 | 0.90 |
| 14 | 0.81 | 0.50 | 0.81 | 0.54 | 0.77 |

- One note cannot say who did what, although an equally large random turn of the tokens can. The roles are in the differences.
- Cutting the event sentence so the two nouns fall in different notes does not bring the answer back, at any cut. The jump from 8 to 16 notes is not separation alone.
- Sharpening (beta 2) raises the margin at layer 14 and lowers it at 7 and 11. Random turns of the same size (5 draws) do not raise it at layer 14.
- The layer-19 recovery in the open lens came through the clean passage below the lens.
- The single note keeps a faint trace of role order (about 0.1 log-odds against 20 clean).

Details in [PAPER.md](PAPER.md), section 7.

Passages for the page and the commands must fit in one context; there is no chunking and no cache, so very long texts are slow.

## Tests

```
python -m unittest -v test_knob test_img_knob test_flux_knob
```

They use tiny random models and download nothing. They check the wiring, not the quality of the output.

## Where it came from

- [Another](https://github.com/anttiluode/Another), the context lens this grew out of.
- The paper, on the text experiments: *One note and a choir*, [PAPER.md](PAPER.md) ([PDF](paper.pdf)).
- The image write-up: [IMAGE.md](IMAGE.md).

Built with Claude. The first SDXL-Turbo version was written by Gemini.

The code is MIT licensed. That does not cover the models: each comes under its own licence, so read it before
commercial use.
