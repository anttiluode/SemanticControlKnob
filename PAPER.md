---
title: "One note and a choir: what a language model can still know after its passage states are collapsed"
author: "Antti Luode (PerceptionLab), in discussion with Claude, ChatGPT and Gemini (\"Neon\")"
date: "16 December 2026"
---

## Abstract

A *context lens* edits the hidden states of a passage at one layer of a frozen language model (Qwen3-1.7B) while the words stay the same. At its strongest setting every passage token is turned to one shared direction, and the model still tells a fluent story about the same setting while names, objects and relations disappear. This note sets down the mathematics of that collapse, separates what follows from the code from what is only a hypothesis, and defines a continuous **contrast knob** and a **sealed** mode that closes the routes around the edit. On who did what, sealed at layers 7 and 11, one shared direction leaves Qwen at chance, although a turn of the same size in random directions leaves it at 81 to 87 percent: what carries the roles is the differences between tokens. Cutting the passage into more separately collapsed pieces brings the answer back, mostly between 8 and 16 pieces, but merely putting the two nouns into different halves of the event sentence does not. Sharpening raises the margin at layer 14, where random turns of the same size leave it unchanged. The detail that seemed to return at layer 19 in the open lens came through the clean copy.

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

5. **How many notes (`notes`).** Cut the passage into $k$ contiguous groups, each collapsed to its own mean, sealed. $k = 1$ is zoom all and one note per token is the untouched model. Where does who-did-what return?
6. **Knob on roles (`beta`).** The who-did-what score at $\beta$ from 0 to 3, sealed, with the random control.
7. **One cut (`split`).** Edit only the event sentence, placed last: collapse it into two notes and move the single cut word by word. The cut either parts the two nouns or leaves them together. If parting them is what matters, the score steps up exactly there.

A linear probe on $\hat m$ would show only that something is decodable by an outside reader. These tests ask whether Qwen itself uses it.

## 7. Results on Qwen (16 December 2026)

Qwen3-1.7B, greedy decoding. The role and knot numbers are from float32 runs; the retellings of 7.6 are from bfloat16. Raw files are in `runs/`. The clean model prefers the true doer on every passage, by about 20 log-odds.

### 7.1 One note

Share of 24 passages per cell in which Qwen prefers the true doer; chance is 0.50. Each cell reads *event first / event last*.

| lens layer | sealed, no lens | note, open | note, sealed |
|---|---|---|---|
| 2 | 1.00 / 1.00 | 0.50 / 0.50 | 0.50 / 0.50 |
| 7 | 0.96 / 1.00 | 0.50 / 0.50 | 0.50 / 0.54 |
| 11 | 0.96 / 0.96 | 0.54 / 0.46 | 0.50 / 0.54 |
| 14 | 0.79 / 0.83 | 0.58 / 0.54 | 0.50 / 0.50 |
| 19 | 0.38 / 0.75 | 0.92 / 0.92 | 0.50 / 0.50 |
| 24 | 0.50 / 0.71 | 1.00 / 1.00 | 0.54 / 0.50 |

- **Layers 7 and 11 are the clean test.** The sealed model can still answer from the passage, and cannot answer from the note.
- **Layers 19 and 24 show the leak.** The same note gives 0.92 to 1.00 open and chance sealed. The question tokens had read the clean passage below the lens.
- **The sealed baseline fails at depth.** From layer 19 up, too few layers remain above the seal to say who did what, even without a lens, so these rows say nothing about what a late note holds. The migration hypothesis is therefore not tested.

**A faint trace.** Averaging the two role orders of a pair cancels what Qwen expects of the nouns. With token lengths made equal, the sealed note then leans toward the true doer by 0.09 to 0.14 log-odds at layers 7 to 24, and by 0.01 at layer 2. The lean is positive for 10, 12, 11, 12 and 11 of 12 verbs at layers 7, 11, 14, 19 and 24. It survived the move from bfloat16 to float32. The layers reuse the same verbs, so these are not independent replications, and it is far too small to change an answer. Giving a passage its partner's note reverses its sign, which by section 3.3 is close to the same measurement read backwards.

### 7.2 Many notes

Sealed, 48 passages per cell: share correct (mean log-odds).

| notes | layer 7 | layer 11 | layer 14 | nouns |
|---|---|---|---|---|
| 1 | 0.52 (+0.09) | 0.52 (+0.12) | 0.50 (+0.13) | together |
| 2 | 0.52 (+0.22) | 0.52 (+0.20) | 0.54 (+0.21) | together |
| 4 | 0.54 (+0.44) | 0.52 (+0.51) | 0.56 (+0.59) | together |
| 8 | 0.56 (+2.22) | 0.54 (+1.72) | 0.54 (+1.30) | together |
| 16 | 0.92 (+12.57) | 0.90 (+12.76) | 0.77 (+4.78) | apart |
| 32 | 0.98 (+23.49) | 0.92 (+13.54) | 0.71 (+2.89) | apart |
| no lens | 0.98 (+21.95) | 0.96 (+15.64) | 0.81 (+4.06) | - |

The margin grows while the two nouns still share a note, and jumps between 8 and 16. At that step the notes get shorter and the nouns come apart together, for every passage, so this run alone cannot say which of the two does it. Section 7.4 tests it.

### 7.3 The knob on roles, and the random control

Sealed, 48 passages per cell. "Random" turns each token as far as the knob does, in a random direction; its cells pool 5 draws, independent for every passage.

| $\beta$ | layer 7 knob | layer 7 random | layer 11 knob | layer 11 random | layer 14 knob | layer 14 random |
|---|---|---|---|---|---|---|
| 0 | 0.52 (+0.1) | 0.87 (+7.1) | 0.52 (+0.1) | 0.82 (+5.8) | 0.50 (+0.1) | 0.81 (+4.0) |
| 0.25 | 0.85 (+3.2) | 0.97 (+16.9) | 0.85 (+3.1) | 0.91 (+10.5) | 0.79 (+2.4) | 0.85 (+4.2) |
| 0.5 | 1.00 (+18.4) | 0.98 (+21.2) | 1.00 (+10.3) | 0.97 (+14.1) | 0.83 (+2.8) | 0.86 (+4.2) |
| 1 | 0.98 (+21.9) | 0.98 (+21.9) | 0.96 (+15.6) | 0.96 (+15.6) | 0.81 (+4.1) | 0.81 (+4.1) |
| 1.5 | 0.98 (+19.4) | 0.98 (+21.8) | 0.88 (+9.0) | 0.97 (+15.1) | 0.85 (+5.2) | 0.85 (+4.1) |
| 2 | 0.96 (+16.7) | 0.98 (+21.4) | 0.69 (+3.5) | 0.97 (+14.0) | 0.85 (+5.6) | 0.85 (+4.1) |
| 3 | 0.92 (+8.1) | 0.98 (+20.1) | 0.60 (+1.5) | 0.93 (+11.5) | 0.85 (+5.1) | 0.84 (+4.0) |

- **The direction of the turn matters.** At $\beta = 0$ the knob leaves chance, while the same angle in random directions leaves 0.81 to 0.87. Removing the differences destroys the roles; disturbing them by as much mostly does not.
- **Layers 7 and 11: sharpening hurts.** At $\beta = 0.5$ one or two more passages come out right, but the mean margin is lower than at $\beta = 1$.
- **Layer 14: sharpening raises the margin**, by 1.56 at $\beta = 2$, on 40 of 48 passages and for all 12 verbs, with two answers corrected and none broken. Random turns of the same size leave the mean where it was (+4.14 against +4.06), and the knob lies above every one of the 5 draws at $\beta$ 1.5, 2 and 3. The gain is in the margin: accuracy is 0.85 for both at $\beta = 2$.

A first run with a single random draw, shared across passages, had suggested that a large random turn helped at layer 14 as much as sharpening did (+5.5). Five draws give +4.0, no gain. That suggestion was chance.

### 7.4 One cut through the event sentence

The event sentence, placed last, was split into two separately collapsed notes, the rest left alone. Sealed, share correct (mean log-odds).

| cut | nouns | layer 7 | layer 11 | layer 14 |
|---|---|---|---|---|
| no lens | - | 1.00 (+23.4) | 1.00 (+17.7) | 0.96 (+6.0) |
| no cut | together | 0.48 (-0.0) | 0.50 (-0.0) | 0.50 (+0.1) |
| before the first noun | together | 0.54 (+0.3) | 0.56 (-0.0) | 0.54 (+0.1) |
| after the first noun | apart | 0.38 (-0.9) | 0.40 (-1.4) | 0.40 (-0.7) |
| after the verb | apart | 0.44 (-0.2) | 0.42 (-0.5) | 0.48 (+0.3) |
| before the second noun | apart | 0.44 (-0.4) | 0.40 (-0.6) | 0.48 (+0.0) |
| after the second noun | together | 0.52 (+0.2) | 0.52 (+0.2) | 0.50 (+0.3) |

**Parting the two nouns does not bring the roles back.** No cut position does. The cuts that part the nouns lean, if anything, the wrong way. So the jump between 8 and 16 notes in 7.2 is not explained by separation alone. Each note here still holds 7 or 8 tokens, the noun mixed with its neighbours, about as coarse as the 8-note case. What returns at 16 notes, about 3 tokens each, is finer resolution, with or without separation as a further need. The test shows that separation is not sufficient; it does not show that it is unnecessary.

### 7.5 The knot, first or last

With identical sentences in both orders, sealed zoom all prefers "swim" to "tie a knot" at every layer tried, for both passages (log-odds $-0.9$ to $-11.7$), while the sealed model without the lens strongly prefers the knot. The position of the knot made no difference that would support section 3.5.

### 7.6 Retellings

- Layer 14, open: the story survives from $\beta = 0.5$ upward.
- Layer 14, sealed: at $\beta = 0$ a calm beach and an unnamed person; at $\beta = 1$ Old Marta, the pier and the net, with the grandson and the knot already gone. So sealing alone costs detail. The random control keeps Old Marta at $\beta$ from 0.1 to 4.
- Layer 19, sealed: the sea itself is lost at $\beta = 1$. "A day at sea" appears once at $\beta = 1.5$, and at $\beta = 2$ it is a day at the beach with a towel and sunscreen.

These are single greedy sentences judged by eye and carry little weight beside 7.3.

### 7.7 What became of the hypotheses

"Attention lives on differences" is supported for roles at layers 7 and 11: the differences the zoom removes carry who did what. It is not the whole story, since one note keeps a faint trace and eight notes a larger one. The bet that the note keeps what happened early is not supported. Whether a late enough mean could carry roles is open, because sealing at depth removes the reader along with the leak.

## 8. Limits

One model and greedy decoding. The role test uses 12 verbs in one kind of short passage with a fixed question form, so the 48 passages are not 48 independent cases; the random control in 7.3 is 5 draws; the knob values that did best were picked from the same data; the retellings use one passage and are judged by eye. The layer sweep of section 4 is from a single recording. Sealing removes attention routes the model was trained with, so sealed behaviour must be compared with the sealed baseline, never with the clean model alone. Editing states at one layer and reading the effect is activation patching, and adding a direction is activation steering; both are well known. We have not seen this continuous, training-free contrast control described elsewhere, but we have not searched thoroughly and claim no priority.

## Related work

- W. Gurnee, N. Sofroniew et al., *Verbalizable Representations Form a Global Workspace in Language Models*, arXiv:2607.15495. Finds abstract, persistent content in a middle band of layers of large models.
- R. Murphy, G. Brostow, *The Platonic Representation Hypothesis in Jacobian-Space*, arXiv:2611.33304. Word directions of different models match approximately up to a rotation.
- K. Brauer, C. M. Verdun, S. Marks, *Reading Between the Dots*, arXiv:2607.03502. Uses cache transplants to show what particular positions carry, the same kind of isolation used here.

## Who did what

The idea, the instrument's direction and every judgement about what to pursue: Antti Luode. The discussion was three-way. Gemini ("Neon") raised the RMSNorm collapse, the causal weighting of the mean and the shared-random pan evidence, and pointed out the second clean route through the question tokens. ChatGPT contributed the collapsed attention sum, the projection view of zoom and the contrast decomposition behind the knob. Claude found the clean-copy leak in the open lens, contributed the dependency statement and the same-words requirement for role tests, and wrote the code and this text. Antti ran the tests on Qwen. ChatGPT pointed out that the first knot passages differed in wording. The AIs corrected each other several times; errors that remain are shared.
