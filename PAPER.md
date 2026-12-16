---
title: "One note and a choir: what a language model can still know after its passage states are collapsed"
author: "Antti Luode (PerceptionLab), in discussion with Claude, ChatGPT and Gemini (\"Neon\")"
date: "16 December 2026"
---

## Abstract

A *context lens* edits the hidden states of a passage at one layer of a frozen language model (Qwen3-1.7B) and lets the model retell the passage. At its strongest setting every passage token is turned to one shared direction, and the model still tells a fluent story about the same setting while names, objects and relations disappear. This note sets down the mathematics of that collapse, separates what follows from the code from what is only a hypothesis, and defines a continuous **contrast knob** and a **sealed** mode that make the hypotheses testable. The first observations came from one passage and a handful of runs. The sealed tests were then run on Qwen. With the clean passage sealed off, a lens at layers 7 and 11 leaves Qwen at chance on who did what, although the sealed model without the lens answers 96 to 100 percent correctly. The detail that seemed to return at layer 19 in the open lens came through the clean copy. The single note is not entirely empty: it carries a trace of the role order of roughly 0.1 log-odds, against about 20 for the clean passage.

## 1. How we got here

In the image tool *Sihti*, removing frequencies from a portrait again and again makes the face disappear. The question behind the context lens was what happens if something like that is done to text *inside* a model: the words stay exactly as they are, and only the model's internal representation of them is blurred. The first build and its controls are in [Another](https://github.com/anttiluode/Another). On the morning after, the author ran a discussion between three AI systems about why it behaves as it does. This note is what survived their corrections of each other.

## 2. The instrument

Let $x_i \in \mathbb{R}^d$, $i = 1 \ldots n$, be the residual states of the passage tokens at the output of layer $L$ ($d = 2048$, 28 layers). The lens "zoom all" replaces them by

$$y_i = r_i\,\hat m, \qquad r_i = \lVert x_i\rVert, \qquad \hat m = \frac{\sum_j x_j}{\lVert \sum_j x_j \rVert}.$$

Every token points the same way and keeps its own length. The sum is of raw vectors, so long tokens weigh more: the shared direction is not an equal vote of the words.

The hook edits layer $L$ only. Layers $0 \ldots L$ keep their clean keys and values for the passage, and the question tokens that follow the passage have already read it cleanly in those layers. We call this the **open** mode.

## 3. What follows from the code

### 3.1 The first layer above the lens

Qwen3 normalises with RMSNorm before attention. Up to its small $\epsilon$, $\mathrm{RMSNorm}(r_i \hat m)$ does not depend on $r_i$. So at layer $L+1$ every passage token has the same value vector $v$ and the same key before rotary position embedding. For any query and head $h$, the passage contributes

$$\sum_{i \in P} a_i v_h = A_h\, v_h, \qquad A_h = \sum_{i \in P} a_i .$$

Position still changes how much attention each place receives. It cannot change *what* is read, because every place holds the same thing. For one layer, the passage is a choir holding a single note: a query can choose how loudly to listen, not whom.

### 3.2 It does not stay a single note

The residual stream still holds $r_i \hat m$. Adding an attention output $\Delta_i$ to it gives a direction that depends on $r_i$ (long tokens turn less), and causal attention makes $\Delta_i$ depend on position (early passage tokens see more of the prompt, late ones more copies of the note). Token states separate again within a layer or two. Neither source of difference knows which word stood where, except through whatever the lengths carry.

### 3.3 The dependency statement

**Statement.** For every layer above $L$, the states at passage positions depend on the passage only through $(\hat m, r_1, \ldots, r_n)$, its length and positions, and the fixed prompt before it.

*Proof.* At the output of layer $L$ this holds by construction. Each later layer computes a passage position from the prompt prefix and passage positions at the layer below (attention is causal) and from the position itself (MLP). The prefix does not depend on the passage. Induction on the layer. $\square$

In open mode the answer can also use (a) the clean passage keys and values of layers $0 \ldots L$, and (b) what the question tokens took from them. So

$$\text{answer} = F\big(\text{clean layers } 0 \ldots L \text{ (two routes)},\ \hat m,\ r\big).$$

In **sealed** mode, nothing after the passage may attend to the passage in layers $0 \ldots L$. The passage still reads itself normally, so $\hat m$ is formed as usual. Both routes close, and

$$\text{answer} = G(\hat m,\ r,\ n,\ \text{prompt}).$$

The test suite checks this exactly: two different passages of equal length, given the same note and the same lengths, leave identical states at every later position when sealed, and different states when open.

This is the central point. **In sealed mode, a detail of the passage can reach the answer only if it is written in the single direction $\hat m$, or in the token lengths.**

### 3.4 The contrast knob

Split each token against the shared direction, $x_i = a_i \hat m + e_i$ with $e_i \perp \hat m$, and set

$$y_i(\beta) = r_i \,\frac{a_i \hat m + \beta e_i}{\lVert a_i \hat m + \beta e_i \rVert}.$$

$\beta = 1$ is the untouched model, $\beta = 0$ is zoom all, $\beta > 1$ sharpens. For $a_i > 0$ the angle $\theta_i$ to the shared direction obeys

$$\tan \theta_i(\beta) = \beta \tan \theta_i(1),$$

so the knob scales token-to-token contrast while keeping every length. A token with $a_i \le 0$ is not covered by this law, and at $\beta = 0$ it is placed on $\hat m$ by definition. (For a window of $w$ tokens, $\hat m$ is the window's own direction.)

### 3.5 Why the mean may lean toward the beginning

Attention is causal. A token at position $t_0$ can influence only the states at $t \ge t_0$, that is $n - t_0 + 1$ of the $n$ terms in the sum. An opening setting can be present in nearly every term; a closing event in only a few. This counts *opportunity*, not strength, and unequal lengths can override it.

## 4. Observations before the sealed tests

All at layer 14 unless stated, one 93-token passage about a harbour, an old woman, a torn net, her grandson and a knot (`Another/runs/`, Qwen3-1.7B).

**Zoom.** The retelling stays fluent. At window 4 the story survives; at 8 the name drifts ("old Mary") and relations slip; at all it becomes "a boy watches a woman sit by the shore, waiting for the wind to calm down".

**Random control, same angle per token.** Every token is turned exactly as far as zoom turns it, in an independent random direction.

| zoom all | cosine at layer 14 | cosine at last layer | retelling |
|---|---|---|---|
| lens | 0.681 | 0.729 | setting only |
| random, same angle | 0.681 | 0.902 | Marta, net, grandson, warning kept |

**Pan, with a shared random control.** Pan adds one vector to every token. In its control, every token gets the *same* random push, so random pushes cannot cancel between tokens.

| strength | real: layer / last | random: layer / last |
|---|---|---|
| 1.0 | 0.897 / 0.867 | 0.890 / 0.967 |
| 1.5 | 0.810 / 0.772 | 0.794 / 0.934 |

So cancellation between tokens is not needed for a random displacement to fade. Later layers respond far less to that direction than to a meaningful one (one direction, one seed).

**Layer sweep, zoom all** (read from a screen recording of the live page; one run per layer):

| lens layer | what the retelling held |
|---|---|
| 2 | jumbled words, no meaning |
| 7 | nature, emotion, transformation |
| 11 | someone alone by the sea, time passing |
| 14 | a boy and a woman, waiting |
| 19 | fishermen, wind, an older woman teaching a knot |

These runs are in open mode. Moving $L$ changes the note *and* leaves more clean layers underneath, so the table cannot say where the detail comes from. Section 7 answers this. The recording also shows the pan slider at 0.53 with an empty target box; it should be at zero in any repeat.

## 5. Hypotheses, as written before the runs

**Attention lives on differences.** What all tokens share may carry setting and mood; who did what may live in how tokens differ. The zoom removes the second.

**Available is not addressable.** A fact may be readable from $\hat m$ by some direction, and still not be something any query can pick out by key. Collapsing removes addressing above $L$; it does not say how much stays available.

**Migration.** With depth, the model may move relational information out of differences *between positions* into directions *within* each state, where it would survive averaging. If so, a single mean taken late enough could tell "the dog chased the cat" from "the cat chased the dog".

**A bet.** The note holds setting plus what happened early, and only weakly who did what to whom.

## 6. The tests

All are in this repository (`knob.py`).

1. **Sealed layer sweep.** Repeat section 4's layer sweep sealed. If the knot still appears at layer 19, the note carries it. If not, it came from the clean layers.
2. **Who did what (`swap`).** Twelve verbs, both role orders, event at the start or the end. The two passages of a pair use *the same words*. This matters: "obeyed" against "disobeyed" would differ in any mean for trivial reasons. Arms: clean; sealed (the baseline for how well Qwen reads through upper layers alone); note only, open and sealed; with lengths made equal; and the partner passage's note. The score is whether Qwen prefers the true doer, and whether the partner's note turns the answer around.
3. **Knot first (`order`).** The same four sentences with the knot sentence at the start or the end. If order in the passage matters, the first survives the collapse better. (The run reported below used an earlier pair that also differed in wording.)
4. **Knob sweep (`sweep`).** $\beta$ from 0 to 4 with the random control. Whether $\beta > 1$ sharpens anything, or only damages, is unknown.

5. **How many notes (`notes`).** Cut the passage into $k$ contiguous groups, each collapsed to its own mean, sealed. $k = 1$ is zoom all and one note per token is the untouched model. Where does who-did-what return, and does it need the two nouns to fall in different notes? *Not yet run.*
6. **Knob on roles (`beta`).** The who-did-what score at $\beta$ from 0 to 3, sealed, with the random control. *Not yet run.*

A linear probe on $\hat m$ would show only that something is decodable by an outside reader. The swap inside the model asks whether Qwen itself uses it.

## 7. Results on Qwen (16 December 2026)

Qwen3-1.7B, bfloat16, greedy decoding. Raw files are in `runs/`.

### 7.1 Who did what

Share of 24 passages per cell in which Qwen prefers the true doer; chance is 0.50. Each cell reads *event first / event last*.

| lens layer | sealed, no lens | note, open | note, sealed |
|---|---|---|---|
| 2 | 1.00 / 1.00 | 0.50 / 0.50 | 0.50 / 0.50 |
| 7 | 0.96 / 1.00 | 0.50 / 0.50 | 0.50 / 0.50 |
| 11 | 0.96 / 0.96 | 0.54 / 0.50 | 0.50 / 0.50 |
| 14 | 0.79 / 0.83 | 0.58 / 0.50 | 0.50 / 0.50 |
| 19 | 0.38 / 0.75 | 0.92 / 0.92 | 0.50 / 0.50 |
| 24 | 0.50 / 0.71 | 1.00 / 1.00 | 0.54 / 0.50 |

The clean model scores 1.00, with a mean margin of about 20 log-odds.

- **Layers 7 and 11 are the clean test.** The sealed model can still answer from the passage, and cannot answer from the note.
- **Layers 19 and 24 show the leak.** The same note gives 0.92 to 1.00 open and chance sealed. The question tokens had read the clean passage below the lens.
- **The sealed baseline fails at depth.** From layer 19 up, too few layers remain above the seal to say who did what, even without a lens, so these rows say nothing about what a late note holds. The migration hypothesis is therefore not tested.

**A faint trace.** Averaging the two role orders of a pair cancels what Qwen expects of the nouns. With token lengths made equal, the sealed note then leans toward the true doer by 0.07 to 0.21 log-odds at layers 7 to 24, and by about zero at layer 2. Counted per verb, the lean is positive for 10, 9, 11, 12 and 12 of 12 verbs at layers 7, 11, 14, 19 and 24. The layers reuse the same verbs, so these are not independent replications, and bfloat16 rounds logits in steps about as large as the effect. It should be measured again in float32. It is far too small to change an answer.

Giving a passage its partner's note reverses the sign of the lean, nearly exactly. By the statement of section 3.3 this is close to the same measurement read backwards, and is not a second witness.

### 7.2 The knot, first or last

Under sealed zoom all, the model prefers "swim" to "tie a knot" at every layer tried, for both passages (log-odds $-1$ to $-13$). Without the lens the sealed model strongly prefers the knot. The position of the knot made no difference that would support section 3.5. The two passages in this run differed in wording as well as order; the code now uses identical sentences.

### 7.3 Retellings and the knob

- Layer 14, open: the story survives from $\beta = 0.5$ upward.
- Layer 14, sealed: at $\beta = 0$ a calm beach and an unnamed person; at $\beta = 1$ Old Marta, the pier and the net, with the grandson and the knot already gone. So sealing alone costs detail. The random control keeps Old Marta at $\beta$ from 0.1 to 4, including where it turns tokens as far as the knob does.
- Layer 19, sealed: the sea itself is lost at $\beta = 1$. "A day at sea" appears once at $\beta = 1.5$, and at $\beta = 2$ it is a day at the beach with a towel and sunscreen.

These are single greedy sentences judged by eye. They suggest that the direction of the knob matters more than the size of the turn. They do not show that $\beta > 1$ sharpens anything.

### 7.4 What became of the hypotheses

At layers 7 and 11, one note does not let Qwen say who did what: what matters for that is in the differences the zoom removes, or at least is not readable from their mean. The note keeps something of the setting. The bet that it keeps what happened early is not supported so far. Whether a late enough mean could carry roles is open, because sealing at depth removes the reader along with the leak.

## 8. Limits

One model and greedy decoding. The role test uses 12 verbs in one kind of short passage with a fixed question form; the retellings use one passage and are judged by eye. The layer sweep of section 4 is from a single recording. Sealing removes attention routes the model was trained with, so sealed behaviour must be compared with the sealed baseline, never with the clean model alone. Editing states at one layer and reading the effect is activation patching, and adding a direction is activation steering; both are well known. We have not seen this continuous, training-free contrast control described elsewhere, but we have not searched thoroughly and claim no priority.

## Related work

- W. Gurnee, N. Sofroniew et al., *Verbalizable Representations Form a Global Workspace in Language Models*, arXiv:2607.15495. Finds abstract, persistent content in a middle band of layers of large models.
- R. Murphy, G. Brostow, *The Platonic Representation Hypothesis in Jacobian-Space*, arXiv:2611.33304. Word directions of different models match approximately up to a rotation.
- K. Brauer, C. M. Verdun, S. Marks, *Reading Between the Dots*, arXiv:2607.03502. Uses cache transplants to show what particular positions carry, the same kind of isolation used here.

## Who did what

The idea, the instrument's direction and every judgement about what to pursue: Antti Luode. The discussion was three-way. Gemini ("Neon") raised the RMSNorm collapse, the causal weighting of the mean and the shared-random pan evidence, and pointed out the second clean route through the question tokens. ChatGPT contributed the collapsed attention sum, the projection view of zoom and the contrast decomposition behind the knob. Claude found the clean-copy leak in the open lens, contributed the dependency statement and the same-words requirement for role tests, and wrote the code and this text. Antti ran the tests on Qwen. ChatGPT pointed out that the first knot passages differed in wording. The AIs corrected each other several times; errors that remain are shared.
