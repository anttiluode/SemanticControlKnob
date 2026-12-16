"""flux_knob on a tiny random FLUX.2 klein pipeline: no downloads, checks the wiring and not the pictures."""
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from diffusers import (AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline,
                       Flux2Transformer2DModel)
from PIL import Image
from transformers import Qwen3Config, Qwen3ForCausalLM

import flux_knob
import img_knob

PROMPT = 'a red dog chasing a blue cat'
SIZE = 128      # 8 x 8 image tokens


class Tok:
    """Enough of the Qwen tokenizer: chat template, one token per word, offsets, right padding."""

    def apply_chat_template(self, messages, **kw):
        return f"<s> user {messages[0]['content']} <end> <assistant> <go>"

    def __call__(self, text, max_length=512, return_offsets_mapping=False, **kw):
        ids, offs, pos = [], [], 0
        for w in text.split():
            a = text.index(w, pos)
            pos = a + len(w)
            ids.append(1 + sum(map(ord, w)) % 500)
            offs.append((a, pos))
        n = len(ids)
        pad = max_length - n
        out = dict(input_ids=torch.tensor([ids + [0] * pad]),
                   attention_mask=torch.tensor([[1] * n + [0] * pad]))
        if return_offsets_mapping:
            out['offset_mapping'] = torch.tensor([offs + [(0, 0)] * pad])
        return out


def tiny_pipe():
    torch.manual_seed(0)
    encoder = Qwen3ForCausalLM(Qwen3Config(vocab_size=512, hidden_size=16, intermediate_size=32, num_hidden_layers=8,
                                           num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                                           max_position_embeddings=1024))
    transformer = Flux2Transformer2DModel(patch_size=1, in_channels=16, num_layers=2, num_single_layers=3,
                                          attention_head_dim=16, num_attention_heads=2, joint_attention_dim=48,
                                          timestep_guidance_channels=32, axes_dims_rope=(4, 4, 4, 4),
                                          guidance_embeds=False)
    vae = AutoencoderKLFlux2(block_out_channels=(4, 4, 4, 4), down_block_types=('DownEncoderBlock2D',) * 4,
                             up_block_types=('UpDecoderBlock2D',) * 4, latent_channels=4, norm_num_groups=1,
                             layers_per_block=1)
    return Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True), vae=vae.eval(),
                              text_encoder=encoder.eval(), tokenizer=Tok(), transformer=transformer.eval(),
                              is_distilled=True)


def pixels(img):
    return np.asarray(img, dtype=np.float32)


class FluxKnob(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pipe = tiny_pipe()
        with mock.patch.object(Flux2KleinPipeline, 'from_pretrained', return_value=pipe):
            cls.lens = flux_knob.KleinLens('tiny', device='cpu')

    def run_(self, **kw):
        return self.lens.generate(PROMPT, **dict(dict(steps=2, size=SIZE, seed=1), **kw))

    def test_our_encoding_is_the_pipelines(self):
        ours, s, e, _ = self.lens.encode(PROMPT)
        theirs = Flux2KleinPipeline._get_qwen3_prompt_embeds(
            self.lens.encoder, self.lens.pipe.tokenizer, PROMPT, device='cpu',
            hidden_states_layers=self.lens.out_layers)
        self.assertTrue(torch.equal(ours, theirs[0]))
        self.assertEqual(e - s, len(PROMPT.split()))

    def test_swapping_never_writes_the_ram_copy(self):
        a, b = torch.nn.Linear(3, 3), torch.nn.BatchNorm1d(3)
        home = [t.data_ptr() for m in (a, b) for t in [*m.parameters(), *m.buffers()]]
        swap = flux_knob.Swapper(torch.float64)    # .to() takes this too: a stand-in that needs no GPU
        swap.use(a)
        self.assertEqual(a.weight.dtype, torch.float64)
        swap.use(b)
        self.assertEqual(a.weight.dtype, torch.float32)
        self.assertEqual(b.running_mean.dtype, torch.float64)
        swap.release()
        self.assertEqual(home, [t.data_ptr() for m in (a, b) for t in [*m.parameters(), *m.buffers()]])

    def test_beta_one_changes_nothing(self):
        base = pixels(self.lens.base_image(PROMPT, 2, SIZE, 1))
        for target in ('text', 'spatial', 'both'):
            self.assertTrue(np.array_equal(pixels(self.run_(target=target, beta=1.0)[0]), base), target)

    def test_sealed_leaves_only_the_word_slots(self):
        args = (1.0, 0, True, False, False, '', 0.0, 0, 1)
        a, _, _ = self.lens.condition(PROMPT, *args, turn=True)
        b, _, _ = self.lens.condition('the old man mends one torn net', *args, turn=True)
        _, s, e, _ = self.lens.encode(PROMPT)
        self.assertTrue(torch.equal(a[:s], b[:s]))
        empty, es, _, _ = self.lens.encode('')
        self.assertTrue(torch.equal(a[e:], empty[es:es + len(a) - e]))
        unsealed, _, _ = self.lens.condition(PROMPT, 1.0, 0, False, False, False, '', 0.0, 0, 1, turn=True)
        self.assertFalse(torch.equal(unsealed[e:], a[e:]))

    def test_every_encoder_layer_reaches_the_slots(self):
        plain = self.lens.condition(PROMPT, 1.0, 0, True, False, False, '', 0.0, 0, 1, turn=True)[0]
        for layer in range(0, self.lens.clip_layers + 1):
            got = self.lens.condition(PROMPT, 0.0, 0, True, False, False, '', 0.0, layer, 1, turn=True)[0]
            self.assertFalse(torch.equal(got, plain), layer)

    def test_collapse_reads_as_one_direction(self):
        for layer in (0, 3):
            m = self.run_(target='text', beta=0.0, clip_layer=layer)[1]
            self.assertLess(m['angle_knob'], 0.2)
            self.assertAlmostEqual(m['rank_knob'], 1.0, places=1)

    def test_every_transformer_block_reaches_the_picture(self):
        base = pixels(self.lens.base_image(PROMPT, 2, SIZE, 1, target='spatial'))
        for block in range(1, len(self.lens.blocks['all']) + 1):
            img, m = self.run_(target='spatial', beta=0.0, stage='all', block=block)
            self.assertEqual(m['blocks'], 1)
            self.assertEqual(m['tokens'], 64)
            self.assertFalse(np.array_equal(pixels(img), base), block)

    def test_stage_end_control_tiles_and_pan(self):
        knob, m = self.run_(target='spatial', beta=0.0, stage='double')
        self.assertEqual(m['blocks'], 1)
        rand, _ = self.run_(target='spatial', beta=0.0, stage='double', control=True)
        self.assertFalse(np.array_equal(pixels(knob), pixels(rand)))
        self.run_(target='spatial', beta=0.0, stage='single', notes=4, step_mode='late')
        self.run_(target='both', beta=2.0, pan='a storm at sea', alpha=0.5, clip_layer=3, sealed=True)

    def test_animation(self):
        base = dict(prompt=PROMPT, target='text', beta=1.0, stage='double', sealed=True, steps=1, size=SIZE, seed=1,
                    clip_layer=3)
        reqs = img_knob.anim_requests(self.lens, base, 'beta', 0.0, 2.0, 5)
        self.assertEqual([r['beta'] for r in reqs], [0.0, 0.5, 1.0, 1.5, 2.0])
        frames = list(img_knob.render_frames(self.lens, reqs))
        for r, im in zip(reqs, frames):        # encoding ahead of time gives the same pictures
            self.assertTrue(np.array_equal(pixels(im), pixels(self.lens.generate(**r)[0])))
        layers = img_knob.anim_requests(self.lens, dict(base, target='spatial', stage='all'), 'layer', 1, 99, 5)
        self.assertEqual([r['block'] for r in layers], [1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            img_knob.anim_requests(self.lens, base, 'alpha', 0, 1, 4)
        with tempfile.TemporaryDirectory() as d:
            paths = img_knob.write_animation(d, frames, fps=8, loop=True)
            with Image.open(paths[0]) as gif:
                self.assertGreater(gif.n_frames, 1)

    def test_layer_sweep_and_page(self):
        req = dict(prompt=PROMPT, target='spatial', beta=0.0, stage='single', steps=1, size=SIZE, seed=1)
        self.assertEqual(len(list(self.lens.layer_sweep(req))), 3)
        for old, _ in flux_knob.PAGE_TEXT:
            self.assertIn(old, img_knob.HTML)


if __name__ == '__main__':
    unittest.main()
