"""Runs img_knob on a tiny random SDXL: checks the hooks, says nothing about real SDXL-Turbo pictures.
Needs diffusers and transformers. python3.13 -m unittest -v test_img_knob"""
import types, unittest
import torch
from diffusers import (AutoencoderKL, AutoPipelineForText2Image, EulerAncestralDiscreteScheduler,
                       StableDiffusionXLPipeline, UNet2DConditionModel)
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection
import img_knob as I


class Tok:
    model_max_length = 77
    added_tokens_encoder = {}

    def __call__(self, p, padding=None, **kw):
        p = p[0] if isinstance(p, list) else p
        ids = [1] + [3 + sum(w.encode()) % 90 for w in p.split()][:75] + [2]
        if padding == 'max_length':
            ids += [2] * (77 - len(ids))
        return types.SimpleNamespace(input_ids=torch.tensor([ids]))

    def tokenize(self, p): return p.split()
    def get_added_vocab(self): return {}
    def batch_decode(self, x): return ['']


def tiny_pipe():
    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64, 64), layers_per_block=2, sample_size=32, in_channels=4, out_channels=4,
        down_block_types=('DownBlock2D', 'CrossAttnDownBlock2D', 'CrossAttnDownBlock2D'),
        up_block_types=('CrossAttnUpBlock2D', 'CrossAttnUpBlock2D', 'UpBlock2D'), attention_head_dim=(2, 4, 4),
        use_linear_projection=True, addition_embed_type='text_time', addition_time_embed_dim=8,
        transformer_layers_per_block=(1, 2, 3), projection_class_embeddings_input_dim=80, cross_attention_dim=64,
        norm_num_groups=8)
    vae = AutoencoderKL(block_out_channels=[32, 32], in_channels=3, out_channels=3, latent_channels=4,
                        down_block_types=['DownEncoderBlock2D'] * 2, up_block_types=['UpDecoderBlock2D'] * 2,
                        norm_num_groups=8, sample_size=64)
    c = dict(vocab_size=100, hidden_size=32, intermediate_size=64, num_attention_heads=4,
             projection_dim=32, bos_token_id=1, eos_token_id=2)
    t1 = CLIPTextModel(CLIPTextConfig(num_hidden_layers=4, **c)).eval()
    t2 = CLIPTextModelWithProjection(CLIPTextConfig(num_hidden_layers=6, **c)).eval()
    return StableDiffusionXLPipeline(
        vae=vae, text_encoder=t1, text_encoder_2=t2, tokenizer=Tok(), tokenizer_2=Tok(), unet=unet.eval(),
        scheduler=EulerAncestralDiscreteScheduler(timestep_spacing='trailing'), add_watermarker=False)


class Lens(unittest.TestCase):
    PROMPT = 'a red car in a quiet room'

    @classmethod
    def setUpClass(cls):
        pipe = tiny_pipe()
        old = AutoPipelineForText2Image.__dict__['from_pretrained']
        AutoPipelineForText2Image.from_pretrained = classmethod(lambda c, *a, **k: pipe)
        try:
            cls.lens = I.TurboLens(device='cpu')
        finally:
            AutoPipelineForText2Image.from_pretrained = old

    def pe_of(self, **kw):
        """The text conditioning and picture that a setting produces."""
        seen = {}
        def grab(mod, args, kwargs):
            seen.setdefault('pe', kwargs['encoder_hidden_states'].clone())
        h = self.lens.unet.register_forward_pre_hook(grab, with_kwargs=True)
        try:
            img, info = self.lens.generate(self.PROMPT, size=64, **kw)
        finally:
            h.remove()
        return seen['pe'], img, info

    def test_identity(self):
        base = self.pe_of()[1]
        for kw in (dict(clip_layer=3), dict(target='spatial', stage='all'), dict(target='spatial', stage='all', block=4)):
            self.assertEqual(I.pixel_diff(self.pe_of(beta=1.0, **kw)[1], base), 0)

    def test_last_clip_layer_reaches_the_unet(self):
        """Editing the layer the pipeline reads: each encoder's words are contrasted on their own."""
        n = len(self.PROMPT.split())
        base = self.pe_of()[0][0, 1:1 + n]
        got = self.pe_of(beta=0.0, clip_layer=self.lens.clip_layers)[0][0, 1:1 + n]
        for half in (slice(0, 32), slice(32, 64)):
            self.assertTrue(torch.allclose(got[:, half], I.contrast_1d(base[:, half], 0.0), atol=1e-5))

    def test_earlier_clip_layers_are_different(self):
        a = self.pe_of(beta=0.0, clip_layer=0)[0]
        b = self.pe_of(beta=0.0, clip_layer=2)[0]
        self.assertGreater((a - b).abs().max().item(), 1e-4)
        self.assertEqual(self.pe_of(beta=0.0, clip_layer=2)[2]['tokens'], len(self.PROMPT.split()))

    def test_one_note_per_word_changes_nothing(self):
        n = len(self.PROMPT.split())
        self.assertEqual(I.pixel_diff(self.pe_of(beta=3.0, notes=n)[1], self.pe_of()[1]), 0)

    def test_every_stage_and_block_is_reached(self):
        base = self.pe_of(target='spatial')[1]
        for stage, mods in self.lens.stages.items():
            _, img, info = self.pe_of(target='spatial', beta=0.0, stage=stage)
            self.assertEqual(info['blocks'], len(mods))
            self.assertGreater(I.pixel_diff(img, base), 0)
        for block in range(1, len(self.lens.blocks['all']) + 1):
            _, img, info = self.pe_of(target='spatial', beta=0.0, stage='all', block=block)
            self.assertEqual(info['blocks'], 1)

    def test_layer_sweep_and_pan(self):
        for req in (dict(target='text', beta=0.0), dict(target='spatial', stage='down2', beta=0.0, control=True)):
            rows = list(self.lens.layer_sweep(dict(prompt=self.PROMPT, size=64, **req)))
            self.assertGreater(len(rows), 1)
        self.pe_of(target='spatial', stage='mid', block=2, pan='a storm', alpha=0.5)
        self.pe_of(beta=0.5, clip_layer=2, pan='a storm', alpha=0.5, sealed=True)


if __name__ == '__main__':
    unittest.main()
