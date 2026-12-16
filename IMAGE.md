# The knob on pictures: SDXL-Turbo

`img_knob.py` puts the contrast knob inside an image model. The prompt and the noise seed stay the same. Only the differences between vectors inside the model are turned down or up.

The first version of the program was written by Gemini ("Neon"). Antti Luode ran it on 16 December 2026. Claude added the layer controls, Enter-to-render, the tests and this text.

![spatial lens, contrast 3.5](images/spatial-high.jpg)

*Spatial lens, β = 3.5, all blocks, late steps. Left: through the knob. Right: the untouched picture.*

## Run

```bat
python3.13 img_knob.py
```

opens `http://127.0.0.1:8768`. It needs PyTorch, diffusers, Transformers and `stabilityai/sdxl-turbo`.

## The one operation

A set of vectors x_i shares a mean direction m. Each vector is split into the part along m and the rest:

```
x_i = a_i m + e_i
y_i = |x_i| * unit(a_i m + beta * e_i)
```

| beta | what happens |
|---|---|
| 0 | every vector points the same way; only its length is left |
| 1 | nothing changes |
| above 1 | each vector is pushed further from the shared direction |

It is the same function as in the [Qwen version](README.md). What differs is which vectors it is given.

## Two places to put it

**Text lens.** The vectors are the prompt's words, as CLIP hands them to the image model. SDXL also gets a summary of the whole prompt (the pooled vector) and empty padding slots that have seen the words. `sealed` replaces both with those of an empty prompt, so the prompt reaches the picture only through the edited words.

**Spatial lens.** The vectors are positions in the picture, inside the UNet while it draws. A 32 x 32 map is 1024 of them. Turning β here changes how different one place in the picture is from another.

## Controls

| control | meaning |
|---|---|
| layer (text) | 0 edits the final text vectors. 1 and up edits after that layer of the two CLIP encoders, and the later layers read the edited words |
| stage, block (spatial) | a UNet stage, and one transformer block inside it. Block 0 edits the stage outputs. Stage `all` numbers every block in one row |
| steps (spatial) | which of the denoising steps are edited |
| notes / tiles | split the words, or the picture, into groups that are each contrasted around their own mean |
| sealed | text lens only |
| flat norms | give every vector the same length |
| random control | turn each vector by the same angle as the knob does, in a random direction |
| random draw number | which random direction |
| Sweep Layers | the current setting, one layer at a time |

Enter in the prompt renders. Shift+Enter makes a new line. From the command line, `--sweep layer`, `--sweep beta` and `--sweep notes` save contact sheets in `runs/`.

The text-lens settings "layer N of N" and "encoder output" are not the same: the first contrasts each CLIP encoder's words on their own, the second contrasts the two glued together.

## What was seen

This is early evidence: a few prompts, one noise seed (42), judged by eye.

**At β = 1 the picture is identical** (pixel difference exactly 0). The hook itself adds nothing.

**The spatial lens changes the picture strongly in both directions.** At β = 3.5 the car and the layout stay, and odd detail grows: richer colour, more ornament, leaves on the pavement. At β = 0 nothing is left but soft blotches, like frosted glass.

![spatial lens, contrast 0](images/spatial-zero.jpg)

*β = 0 on all blocks, late steps: every position points the same way.*

This is what the maths says should happen at β = 0. With one shared direction, places differ only in vector length, and that is not enough to hold a picture.

**The text lens is gentler and stranger.** A small turn of the knob (β = 1.18, cosine 0.997 to the original) gave a different car in a similar room.

![text lens, contrast 1.18](images/text-lens.jpg)

*Text lens, sealed, β = 1.18. Left: through the knob. Right: the sealed baseline.*

**Four groups did nothing to a four-word prompt.** This is not a fault. With one word in each group, a word has nothing to differ from, so every β leaves it as it is. With two groups or one, the words are compared and the picture moves.

## What is not known

- **Whether the knob's direction is special here.** SDXL-Turbo reacts strongly to small changes, as the text lens example shows. A random turn of the same size might change the picture as much. The random control is the test, and these pictures were not compared with it. In the Qwen version one random draw once misled us, so use several.
- **What the layers do.** The layer controls are new and have been tried only on a tiny random stand-in model.
- **Whether β above 1 improves anything.** "More odd detail" is a change, not yet a gain.
- **Binding.** In the sealed runs with a dog and a cat, the baseline already drew one animal, so they could not test who chases whom.
- The `pan` slider does nothing while its text box is empty.

## Related work

Changing features inside a diffusion model at inference time, without training, is an active area. [FreeU](https://arxiv.org/abs/2309.11497) re-weights the UNet's backbone and skip features to improve quality. [Omegance](https://arxiv.org/abs/2411.17769) uses a single parameter to control the amount of detail. We have not found this particular knob (contrast around the shared direction, keeping every length, on words or picture positions), but we have only searched briefly and claim no priority.

## A newer model: FLUX.2 [klein] 4B

`flux_knob.py` puts the same knob on [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
(January 2026, Apache 2.0, 4 steps). Same page, controls and sweeps.

```
pip install -U diffusers transformers accelerate
python3.13 flux_knob.py          # http://127.0.0.1:8769/
```

The first run downloads roughly 16 GB and needs `brotli` 1.2.0 or newer. The text encoder and the transformer take
turns on the GPU, which is how it fits a 12 GB card. Their weights stay in ordinary RAM the whole time and the GPU
gets a copy: the usual offload, which copies them back, crashed on Windows with 24 GB of RAM.

Two things differ from SDXL-Turbo, so the two sets of pictures are not the same experiment:

- **Text.** The words are read by Qwen3, the model family of the text experiments here. The image model takes its
  states after encoder layers 9, 18 and 27. Layer 0 on the slider contrasts each of those three; layer L edits
  inside the encoder. There is no pooled vector. Sealing replaces every slot after the words with the slots of an
  empty prompt.
- **Spatial.** There is no UNet. The knob turns the image tokens in the transformer's running state after a block,
  not an attention module's contribution, so expect the same β to hit harder.

Tested only on a tiny random copy of the pipeline (`test_flux_knob.py`): β=1 is pixel-identical, the encoding
matches the pipeline's own, and every block and layer is reached. No pictures from the real weights have been
looked at yet.


## Animation

The **Animate** panel (both `img_knob.py` and `flux_knob.py`) takes the current settings and moves one of them, β,
layer or pan α, over a number of frames with the same noise seed. It writes PNG frames, `anim.gif` and, if
`imageio` and `imageio-ffmpeg` are installed, `anim.mp4` into `runs/<time>-anim/`, with the settings beside them.

A smooth change of β need not give a smooth film: a 4-step model can jump between neighbouring frames. This is a
parameter sweep played back, not a feedback loop of the Deforum kind, where each frame is made from the one before.
