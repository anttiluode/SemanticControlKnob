# SemanticControlKnob

Video of me using it: https://youtube.com/live/Qd-BHyasUSY 

Can make things like this: 

![gif](download.gif)

![pic](pic.png)

One knob for how different a passage's tokens are from each other inside a frozen model. The words never change.
It started as a text experiment in Qwen and now also turns inside two image models.

**Pictures:** [IMAGE.md](IMAGE.md): the same knob inside SDXL-Turbo (`img_knob.py`) and FLUX.2 [klein] 4B (`flux_knob.py`).

**Paper:** [PAPER.md](PAPER.md) ([PDF](paper.pdf)): *One note and a choir*. Follows [Another](https://github.com/anttiluode/Another), the context lens.

```
beta = 0     every passage token points the same way (the lens "zoom all")
beta = 1     Qwen untouched
beta > 1     differences sharpened
```

`sealed` closes the leak found in the lens: the question and answer can no longer read the clean passage below the lens layer, so what they know of it comes through the edit.

## Getting started

You need Python 3 (used so far with 3.13) and, for the image programs, an NVIDIA card. The author runs all three on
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

Run one of the three. Each opens a page in your browser and downloads its model the first time.

| command | what you get | model (download) | model licence |
|---|---|---|---|
| `python knob.py` | text: what Qwen retells with the knob turned | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (a few GB) | Apache 2.0 |
| `python img_knob.py` | pictures, fast | [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) (several GB) | Stability AI non-commercial community licence |
| `python flux_knob.py` | pictures, newer model | [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (about 16 GB) | Apache 2.0 |

The MIT licence below covers this code only. Each model comes under its own licence; read it before commercial use.

The pages run on your own machine only (127.0.0.1). `knob.py` also runs without a GPU, slowly.

**If something fails**

| message | what to do |
|---|---|
| `process() takes no keyword arguments` while downloading | `python -m pip install -U "brotli>=1.2.0"` |
| downloads stall or fail in the Xet downloader | set the environment variable `HF_HUB_DISABLE_XET=1` and run again |
| no `Flux2KleinPipeline` | `python -m pip install -U diffusers transformers` |
| a warning about symlinks on Windows | harmless |
| the process ends during loading with no message | check free RAM and page file; `flux_knob.py` prints both at start |

## Text experiments (`knob.py`)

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
python -m unittest -v test_knob test_img_knob test_flux_knob
```

| command | asks |
|---|---|
| `order` | does the knot survive the collapse better if it comes first? |
| `swap` | can one vector tell "the dog chased the cat" from "the cat chased the dog", and does Qwen use it? |
| `sweep` | what each beta retells, open and sealed, knob and random control |
| `notes` | sealed: cut the passage into 1, 2, 4 ... notes; when does who-did-what come back? |
| `beta` | sealed: the who-did-what score from beta 0 to 3, random control over 5 draws |
| `split` | sealed: cut the event sentence into two notes; does it matter whether the cut parts the two nouns? |

The tests use tiny random models and download nothing. Each command writes `runs/<time>-<name>/report.md` and `results.json`. Push them and they can be read.

## Results so far (Qwen3-1.7B, sealed, float32)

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

Built with Claude. MIT.
