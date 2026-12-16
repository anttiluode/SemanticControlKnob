"""Runs on a tiny random Qwen3: checks the machinery, says nothing about what real Qwen does."""
import math, unittest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
import knob as K


class Tok:
    eos_token_id = None
    def encode(self, s, **kw): return [3 + b % 200 for b in s.encode()]
    def decode(self, x, **kw): return bytes(max(32, min(126, i % 128)) for i in x).decode()
    def apply_chat_template(self, turns, **kw): return '<u>' + turns[0]['content'] + '</u><a>'


def tiny():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, attn_implementation='sdpa')
    return K.Qwen(Qwen3ForCausalLM(cfg).eval(), Tok())


class Maths(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.x = torch.randn(20, 32) + 2

    def test_one_is_identity(self):
        self.assertTrue(torch.equal(K.contrast(self.x, 1), self.x))

    def test_zero_is_zoom_all(self):
        y = K.contrast(self.x, 0)
        m = K.unit(self.x.mean(0))
        self.assertTrue(torch.allclose(y, self.x.norm(dim=-1, keepdim=True) * m, atol=1e-5))

    def test_norms_kept(self):
        for b in (0, 0.3, 2, 10):
            self.assertTrue(torch.allclose(K.contrast(self.x, b).norm(dim=-1), self.x.norm(dim=-1), atol=1e-4))

    def test_tangent_law(self):
        """tan(angle to shared direction) is multiplied by beta."""
        m = K.unit(self.x.mean(0))
        def tan(v):
            c = K.unit(v) @ m
            return (1 - c ** 2).sqrt() / c
        for b in (0.2, 3.0):
            self.assertTrue(torch.allclose(tan(K.contrast(self.x, b)), b * tan(self.x), rtol=1e-3))

    def test_windows_are_independent(self):
        other = self.x.clone()
        other[8:] += 1
        self.assertTrue(torch.allclose(K.contrast(self.x, 0.5, 8)[:8], K.contrast(other, 0.5, 8)[:8]))

    def test_chord(self):
        self.assertTrue(torch.allclose(K.chord(self.x, 1), K.contrast(self.x, 0)))
        self.assertTrue(torch.allclose(K.chord(self.x, 20), self.x, atol=1e-5))     # a note per token = untouched
        self.assertTrue(torch.allclose(K.chord(self.x, 99), self.x, atol=1e-5))
        y = K.chord(self.x, 4)
        self.assertEqual(len({tuple(r.tolist()) for r in (K.unit(y) * 1e3).round()}), 4)

    def test_control_turns_by_the_same_angle(self):
        y = K.contrast(self.x, 0)
        r = K.rotate_like(self.x, y)
        cos = torch.nn.functional.cosine_similarity
        self.assertTrue(torch.allclose(cos(self.x, r, dim=-1), cos(self.x, y, dim=-1), atol=1e-5))

    def test_seal_mask(self):
        m = K.seal_mask(8, (2, 5), self.x)[0, 0]
        blocked = m < -1e30
        self.assertTrue(blocked[5:, 2:5].all())
        self.assertFalse(blocked[4, 2:5].any())
        self.assertFalse(blocked[6, :2].any())


class Model(unittest.TestCase):
    A = 'the dog chased the cat.'
    B = 'a red fox ran up a tree'

    def setUp(self):
        self.q = tiny()
        self.assertEqual(len(self.A), len(self.B))

    def run_(self, text, edit, sealed, layer=1):
        ids, span = self.q.prompt(text, 'who?')
        return self.q.forward(ids, span, layer, edit, sealed)[span[1]:]

    def test_hook_that_changes_nothing(self):
        a = self.run_(self.A, None, False)
        b = self.run_(self.A, lambda x: x, False)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_full_mask_without_passage_block_matches_the_model(self):
        ids, span = self.q.prompt(self.A, 'who?')
        a = self.q.forward(ids, span, 1)
        hooks = []
        def plain(mod, args, kwargs):
            h = args[0] if args else kwargs['hidden_states']
            return args, dict(kwargs, attention_mask=K.seal_mask(len(ids), (0, 0), h))
        hooks = [b.self_attn.register_forward_pre_hook(plain, with_kwargs=True) for b in self.q.layers]
        b = self.q.forward(ids, span, 1)
        for h in hooks:
            h.remove()
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_theorem_sealed_answer_depends_only_on_the_note(self):
        """Two different passages of equal length, same note, same length per token, sealed:
        everything after the passage is identical."""
        m, r = self.q.note(self.A, 1, 'who?')
        e = self.q.edit(note=m, flat=r)
        a, b = self.run_(self.A, e, True), self.run_(self.B, e, True)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_the_leak_is_real_when_open(self):
        m, r = self.q.note(self.A, 1, 'who?')
        e = self.q.edit(note=m, flat=r)
        a, b = self.run_(self.A, e, False), self.run_(self.B, e, False)
        self.assertGreater((a - b).abs().max().item(), 1e-3)

    def test_sealed_still_reads_the_passage_above_the_lens(self):
        a, b = self.run_(self.A, None, True), self.run_(self.B, None, True)
        self.assertGreater((a - b).abs().max().item(), 1e-3)

    def test_logp_matches_forward(self):
        v = self.q.logp(self.A, 1, 'xy', ask='who?', stem='the ')
        self.assertTrue(math.isfinite(v) and v < 0)

    def test_pairs_use_the_same_words(self):
        for it in K.pairs():
            self.assertEqual(sorted(it['text'].replace('.', '').split()), sorted(it['partner'].replace('.', '').split()))
            self.assertNotEqual(it['text'], it['partner'])

    def test_order_uses_the_same_sentences(self):
        self.assertEqual(sorted(K.KNOT_FIRST.split()), sorted(K.KNOT_LAST.split()))
        self.assertNotEqual(K.KNOT_FIRST, K.KNOT_LAST)

    def test_nouns_apart(self):
        for it in K.pairs()[:8]:
            self.assertFalse(K.apart(self.q, it, 1, 1))
            self.assertTrue(K.apart(self.q, it, 1, 10_000))

    def test_split_design(self):
        for it in K.split_items():
            start, ends = K.marks(self.q, it)
            ids, (s0, s1) = self.q.prompt(it['text'], 'who?')
            self.assertEqual(ends[-1], s1 - s0)                                  # the event closes the passage
            self.assertEqual(ids[s0 + start:s1], self.q.enc(' ' + it['event']))
            words = it['event'].split()
            self.assertEqual([words[5], words[8]], [it['right'], it['wrong']])   # where split() expects the nouns

    def test_cut_edit_touches_only_the_event(self):
        x = torch.randn(12, 16) + 1
        y = K.cut_edit(4, [8], 12)(x)
        self.assertTrue(torch.equal(y[:4], x[:4]))
        self.assertTrue(torch.allclose(y[4:8], K.contrast(x[4:8], 0)))
        self.assertTrue(torch.allclose(y[8:], K.contrast(x[8:], 0)))

    def test_experiments_run(self):
        import argparse, shutil, tempfile
        old, K.HERE_RUNS = K.rundir, tempfile.mkdtemp()
        K.rundir = lambda name: K.HERE_RUNS
        try:
            K.swap(self.q, argparse.Namespace(layers=[1], limit=2))
            K.order(self.q, argparse.Namespace(layers=[1]))
            K.notes(self.q, argparse.Namespace(layers=[1], limit=2))
            K.beta(self.q, argparse.Namespace(layers=[1], limit=2, seeds=2))
            K.split(self.q, argparse.Namespace(layers=[1], limit=2))
            r = self.q.look(self.A, 1, 0.5, sealed=True, control=True, max_new=3)
            self.assertIn('answer', r)
        finally:
            K.rundir = old
            shutil.rmtree(K.HERE_RUNS)


if __name__ == '__main__':
    unittest.main()
