"""Semantic contrast knob for a frozen Qwen3, and the tests that say what it can and cannot mean.

At one layer L, every passage token x_i is split against the mean direction m of its window:
    x_i = a_i m + e_i            (e_i is what makes this token different)
    y_i = |x_i| * unit(a_i m + beta e_i)
beta = 0 is the context lens "zoom all", beta = 1 is Qwen untouched, beta > 1 sharpens.

  open    : the lens edits the passage at layer L only. Everything after the passage still read the
            clean passage in layers 0..L (the leak).
  sealed  : the question and the answer may not attend to the passage in layers 0..L, so they know
            the passage only through the layers above the lens. The passage itself is read normally.

    python3.13 knob.py                      local page with the slider
    python3.13 -u knob.py sweep --layer 14  beta sweep on sample.txt, lens and random control
    python3.13 -u knob.py swap              who-did-what pairs: does one vector carry word order?
    python3.13 -u knob.py order             does the knot survive if it comes first?
    python3.13 -u knob.py notes             sealed: how many notes until who-did-what comes back?
    python3.13 -u knob.py beta              sealed: who-did-what across the knob, random control over --seeds draws
    python3.13 -u knob.py split             sealed: cut the event sentence in two; does it matter if the cut parts the nouns?
    add --dtype float32 for the small log-odds (bfloat16 rounds logits about as coarsely as the effect)
    python3.13 -m unittest -v test_knob
"""
import argparse, json, os, sys, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ASK = 'Retell the passage in your own words, in two or three sentences.'
MARK = '\x00PASSAGE\x00'
DTYPE = ''
BETAS = [0, 0.1, 0.25, 0.5, 1, 1.5, 2, 4]
ROLE_BETAS = [0, 0.25, 0.5, 1, 1.5, 2, 3]
NOTES = [1, 2, 4, 8, 16, 32]


# ------------------------------------------------------------------ maths
def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def windows(n, w):
    w = n if w <= 0 else w
    return [(s, min(n, s + w)) for s in range(0, n, w)]


def contrast(x, beta, w=0):
    """x: tokens x features. w: window in tokens (0 = whole passage). Token lengths are kept."""
    if beta == 1:
        return x
    y = torch.empty_like(x)
    for s, t in windows(x.shape[0], w):
        part = x[s:t]
        m = unit(part.mean(0))
        if beta == 0:
            d = m.expand_as(part)
        else:
            a = (part @ m).unsqueeze(-1)
            d = unit(a * m + beta * (part - a * m))
        y[s:t] = part.norm(dim=-1, keepdim=True) * d
    return y


def chord(x, k):
    """k notes: cut the passage into k contiguous groups and zoom each group to its own mean."""
    return torch.cat([contrast(part, 0) for part in x.tensor_split(min(k, x.shape[0]))])


def rotate_like(x, y, seed=7919):
    """Control: turn every token by the same angle the knob turned it, toward a random direction."""
    g = torch.Generator().manual_seed(seed)
    xh = unit(x)
    cos = torch.nn.functional.cosine_similarity(x, y, dim=-1).clamp(-1, 1).unsqueeze(-1)
    u = torch.randn(x.shape, generator=g).to(x.device, x.dtype)
    u = unit(u - (u * xh).sum(-1, keepdim=True) * xh)
    return y.norm(dim=-1, keepdim=True) * (cos * xh + (1 - cos ** 2).clamp_min(0).sqrt() * u)


def seal_mask(n, span, like):
    """Causal mask (1, 1, n, n) in which nothing after the passage may attend to the passage."""
    s0, s1 = span
    ok = torch.ones(n, n, dtype=torch.bool, device=like.device).tril()
    ok[s1:, s0:s1] = False
    m = torch.zeros(n, n, dtype=like.dtype, device=like.device)
    return m.masked_fill(~ok, torch.finfo(like.dtype).min)[None, None]


# ------------------------------------------------------------------ Qwen
class Qwen:
    def __init__(self, model, tok, device='cpu'):
        self.model, self.tok, self.device = model, tok, device
        self.layers = model.model.layers
        self.lock = Lock()

    def enc(self, s):
        return list(self.tok.encode(s, add_special_tokens=False)) if s else []

    def prompt(self, text, ask):
        user = f'Here is a passage:\n\n{MARK}\n\n{ask}'
        turns = [dict(role='user', content=user)]
        try:
            full = self.tok.apply_chat_template(turns, add_generation_prompt=True, enable_thinking=False, tokenize=False)
        except TypeError:
            full = self.tok.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)
        pre, post = full.split(MARK)
        a, b, c = self.enc(pre), self.enc(text), self.enc(post)
        if len(b) < 2:
            raise ValueError('the passage needs at least two tokens')
        return a + b + c, (len(a), len(a) + len(b))

    @torch.no_grad()
    def forward(self, ids, span, layer, edit=None, sealed=False, grab=None):
        """One full pass, no cache: what you see is exactly what the hooks did."""
        s0, s1 = span
        hooks, n = [], len(ids)

        def at_layer(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            x = h[0, s0:s1].float()
            y = x if edit is None else edit(x)
            if grab is not None:
                grab['x'], grab['y'] = x.clone(), y.clone()
            if edit is None:
                return None
            h = h.clone()
            h[0, s0:s1] = y.to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        def seal(mod, args, kwargs):
            h = args[0] if args else kwargs['hidden_states']
            kwargs = dict(kwargs)
            kwargs['attention_mask'] = seal_mask(n, span, h)
            return args, kwargs

        hooks.append(self.layers[layer].register_forward_hook(at_layer))
        if sealed:
            for block in self.layers[:layer + 1]:
                hooks.append(block.self_attn.register_forward_pre_hook(seal, with_kwargs=True))
        try:
            x = torch.tensor([ids], device=self.device)
            return self.model(input_ids=x, use_cache=False).logits[0].float()
        finally:
            for h in hooks:
                h.remove()

    def states(self, text, layer, ask=ASK):
        """Clean passage states at the lens layer."""
        ids, span = self.prompt(text, ask)
        grab = {}
        self.forward(ids, span, layer, grab=grab)
        return grab['x']

    def note(self, text, layer, ask=ASK):
        """(mean direction, mean token length) of a passage: the single note and its loudness."""
        x = self.states(text, layer, ask)
        return unit(x.mean(0)), x.norm(dim=-1).mean()

    def edit(self, beta=1.0, window=0, control=False, note=None, flat=None, seed=7919):
        """note: replace every token by this direction (another passage's note, say).
        flat: give every token this length instead of its own."""
        def f(x):
            if note is None:
                y = contrast(x, beta, window)
            else:
                y = x.norm(dim=-1, keepdim=True) * note.to(x.device, x.dtype).expand_as(x)
            if flat is not None:
                y = unit(y) * flat.to(x.device, x.dtype)
            return rotate_like(x, y, seed) if control else y
        neutral = note is None and flat is None and beta == 1
        return None if neutral else f

    def answer(self, text, layer, edit=None, sealed=False, ask=ASK, max_new=90, stem=''):
        ids, span = self.prompt(text, ask)
        ids = ids + self.enc(stem)
        stops = {i for i in (getattr(self.tok, 'eos_token_id', None),) if isinstance(i, int)}
        new = []
        for _ in range(max_new):
            nxt = self.forward(ids + new, span, layer, edit, sealed)[-1].argmax().item()
            if nxt in stops:
                break
            new.append(nxt)
        return self.tok.decode(new, skip_special_tokens=True).strip()

    def logp(self, text, layer, candidate, edit=None, sealed=False, ask=ASK, stem=''):
        """Log-probability of a candidate continuation."""
        ids, span = self.prompt(text, ask)
        ids, c = ids + self.enc(stem), self.enc(candidate)
        lp = self.forward(ids + c[:-1], span, layer, edit, sealed).log_softmax(-1)
        return sum(lp[len(ids) - 1 + i, t].item() for i, t in enumerate(c))

    def look(self, text, layer, beta, window=0, sealed=False, control=False, ask=ASK, max_new=90):
        x = self.states(text, layer, ask)
        y = x if (e := self.edit(beta, window, control)) is None else e(x)
        m = unit(x.mean(0))
        angle = lambda v: torch.rad2deg(torch.arccos((unit(v) @ m).clamp(-1, 1))).mean().item()
        return dict(answer=self.answer(text, layer, e, sealed, ask, max_new),
                    cos=torch.nn.functional.cosine_similarity(x, y, dim=-1).mean().item(),
                    angle=angle(x), angle_knob=angle(y), against=int((x @ m <= 0).sum()), tokens=x.shape[0])


# ------------------------------------------------------------------ experiments
def rundir(name):
    d = os.path.join(HERE, 'runs', time.strftime('%Y%m%d-%H%M%S-') + name)
    os.makedirs(d, exist_ok=True)
    return d


def save(d, data, report):
    if DTYPE:
        report = report + f'\nprecision: {DTYPE}\n'
    with open(os.path.join(d, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
    with open(os.path.join(d, 'report.md'), 'w', encoding='utf-8') as f:
        f.write(report)
    print('\n' + report + '\nsaved in ' + d)


def sweep(q, args):
    text = open(args.text, encoding='utf-8').read().strip()
    rows, out = [], [f'# beta sweep, layer {args.layer}, window {args.window or "all"}\n']
    for sealed in (False, True):
        for control in (False, True):
            out.append(f'\n## {"sealed" if sealed else "open"}, {"random control" if control else "knob"}\n')
            for beta in BETAS:
                r = q.look(text, args.layer, beta, args.window, sealed, control, max_new=args.max_new)
                rows.append(dict(beta=beta, sealed=sealed, control=control, **r))
                out.append(f'- beta {beta} (angle {r["angle"]:.1f} -> {r["angle_knob"]:.1f} deg, cos {r["cos"]:.3f}): {r["answer"]}')
                print(out[-1])
    save(rundir('sweep'), rows, '\n'.join(out) + '\n')


# the same words, the roles exchanged: a bag of words cannot tell the two apart
VERBS = [('chased', 'dog', 'cat'), ('warned', 'boy', 'fisherman'), ('paid', 'doctor', 'farmer'),
         ('carried', 'girl', 'man'), ('followed', 'fox', 'goat'), ('thanked', 'nurse', 'baker'),
         ('called', 'king', 'sailor'), ('pushed', 'horse', 'bull'), ('helped', 'teacher', 'driver'),
         ('painted', 'woman', 'child'), ('taught', 'monk', 'soldier'), ('found', 'hunter', 'priest')]
BEFORE = 'It was a grey morning by the harbour. The wind was cold and the boats knocked against the pier.'
AFTER = 'The tide was low all day. Gulls stood on the wet stones and nobody else came down to the water.'
ARMS = ['clean', 'sealed', 'open note', 'sealed note', 'sealed note flat', 'sealed partner note', 'sealed partner note flat']


def pairs():
    """Each item: the passage, its partner (roles exchanged), and who did it."""
    out = []
    for verb, a, b in VERBS:
        for place in ('early', 'late'):
            for x, y in ((a, b), (b, a)):
                def passage(s, o):
                    event = f'The {s} {verb} the {o}.'
                    return f'{event} {BEFORE} {AFTER}' if place == 'early' else f'{BEFORE} {AFTER} {event}'
                out.append(dict(verb=verb, place=place, text=passage(x, y), partner=passage(y, x), right=x, wrong=y))
    return out


def arm(q, item, layer, name):
    """Log-odds that Qwen names the true doer of THIS passage."""
    ask = f'Who {item["verb"]} whom in the passage?'
    stem = f'The one who {item["verb"]} was the'
    edit = None
    if 'note' in name:
        m, r = q.note(item['partner'] if 'partner' in name else item['text'], layer, ask)
        edit = q.edit(note=m, flat=r if 'flat' in name else None)
    sealed = name.startswith('sealed')
    lp = lambda c: q.logp(item['text'], layer, ' ' + c, edit, sealed, ask, stem)
    return lp(item['right']) - lp(item['wrong'])


def swap(q, args):
    items, rows = pairs()[:args.limit or None], []
    for layer in args.layers:
        for name in ARMS:
            if name == 'clean' and layer != args.layers[0]:
                continue
            for it in items:
                rows.append(dict(layer=layer, arm=name, place=it['place'], verb=it['verb'], right=it['right'],
                                 odds=arm(q, it, layer, name)))
            print(f'  layer {layer}  {name}', flush=True)

    def acc(layer, name, place):
        v = [r['odds'] for r in rows if r['arm'] == name and r['place'] == place and (name == 'clean' or r['layer'] == layer)]
        return f'{sum(o > 0 for o in v) / len(v):.2f} ({sum(v) / len(v):+.2f})' if v else '-'

    out = ['# who did what: share of passages where Qwen prefers the true doer (mean log-odds). Chance = 0.50.',
           'For "partner note" a score BELOW 0.50 means the answer followed the other passage\'s note.\n',
           '| layer | arm | event first | event last |', '|---|---|---|---|']
    for layer in args.layers:
        out += [f'| {layer} | {n} | {acc(layer, n, "early")} | {acc(layer, n, "late")} |' for n in ARMS]
    save(rundir('swap'), rows, '\n'.join(out) + '\n')


KNOT = 'The boy sat beside Old Marta and learned how to tie the knot that holds when everything else gives way.'
REST = ('At dawn the fishing boats left the harbour one by one. Old Marta stayed on the pier, mending a net that '
        'had torn on the rocks the night before. Her grandson had wanted to go out with the others, but the wind was '
        'turning and she told him the sea would be angry by noon.')
KNOT_FIRST, KNOT_LAST = f'{KNOT} {REST}', f'{REST} {KNOT}'


def order(q, args):
    ask, stem = 'What did the boy learn?', 'The boy learned how to'
    rows, out = [], ['# the knot first or last: log-odds of "tie a knot" over "swim", zoom all\n',
                     '| layer | arm | knot first | knot last |', '|---|---|---|---|']
    for layer in args.layers:
        for name, edit, sealed in (('open', q.edit(beta=0), False), ('sealed, no lens', None, True),
                                   ('sealed, zoom all', q.edit(beta=0), True)):
            v = {}
            for where, text in (('first', KNOT_FIRST), ('last', KNOT_LAST)):
                lp = lambda c: q.logp(text, layer, c, edit, sealed, ask, stem)
                v[where] = lp(' tie a knot') - lp(' swim')
            rows.append(dict(layer=layer, arm=name, **v))
            out.append(f'| {layer} | {name} | {v["first"]:+.2f} | {v["last"]:+.2f} |')
            print(out[-1], flush=True)
    save(rundir('order'), rows, '\n'.join(out) + '\n')


def odds(q, item, layer, edit):
    """Sealed log-odds that Qwen names the true doer, under an edit."""
    ask = f'Who {item["verb"]} whom in the passage?'
    stem = f'The one who {item["verb"]} was the'
    lp = lambda c: q.logp(item['text'], layer, ' ' + c, edit, True, ask, stem)
    return lp(item['right']) - lp(item['wrong'])


def apart(q, item, layer, k):
    """True if the two nouns fall in different notes."""
    ids, (s0, s1) = q.prompt(item['text'], f'Who {item["verb"]} whom in the passage?')
    text, n = item['text'], s1 - s0
    group = [g for g, part in enumerate(torch.arange(n).tensor_split(min(k, n))) for _ in part]
    low = text.lower()
    at = [min(n, len(q.enc(text[:low.index(f'the {w}') + 4 + len(w)]))) - 1 for w in (item['right'], item['wrong'])]
    return group[at[0]] != group[at[1]]


def score(v):
    return f'{sum(o > 0 for o in v) / len(v):.2f} ({sum(v) / len(v):+.2f})' if v else '-'


ROLE_NOTE = ('Sealed. Share of passages where Qwen prefers the true doer (mean log-odds). Chance = 0.50.\n'
             'Every pair is asked in both role orders, so the mean log-odds cancels what Qwen expects of the nouns.\n')


def notes(q, args):
    items, rows = pairs()[:args.limit or None], []
    out = ['# how many notes until who did what comes back?', ROLE_NOTE,
           '"apart" = items where the two nouns fall in different notes, "together" = in the same note.\n',
           '| layer | notes | event first | event last | nouns apart (n) | nouns together (n) |', '|---|---|---|---|---|---|']
    for layer in args.layers:
        for k in NOTES + [0]:                                       # 0 = no lens
            edit = None if k == 0 else (lambda x, k=k: chord(x, k))
            new = [dict(layer=layer, notes=k, place=it['place'], verb=it['verb'], right=it['right'],
                        apart=True if k == 0 else apart(q, it, layer, k), odds=odds(q, it, layer, edit))
                   for it in items]
            rows += new
            v = lambda key, val: [r['odds'] for r in new if r[key] == val]
            both = (['-', '-'] if k == 0 else
                    [f'{score(v("apart", a))} ({len(v("apart", a))})' for a in (True, False)])
            out.append(f'| {layer} | {k or "no lens"} | {score(v("place", "early"))} | {score(v("place", "late"))} '
                       f'| {both[0]} | {both[1]} |')
            print(out[-1], flush=True)
    save(rundir('notes'), rows, '\n'.join(out) + '\n')


def beta(q, args):
    items, rows = pairs()[:args.limit or None], []
    base = {}
    out = ['# who did what across the knob', ROLE_NOTE,
           f'"random" turns each token as far as the knob does, in a random direction: {args.seeds} draws, '
           'independent for every passage. "range" is the lowest and highest mean log-odds among the draws.',
           '"up" = passages whose log-odds are higher than under beta 1.\n',
           '| layer | beta | knob | knob up | random, mean of draws | random range | random up |',
           '|---|---|---|---|---|---|---|']
    for layer in args.layers:
        base = [odds(q, it, layer, None) for it in items]
        for b in ROLE_BETAS:
            def run(control, draw):
                got = []
                for i, it in enumerate(items):
                    o = base[i] if b == 1 else odds(q, it, layer, q.edit(b, control=control, seed=draw * 1009 + i))
                    got.append(o)
                    rows.append(dict(layer=layer, beta=b, control=control, draw=draw, item=i,
                                     place=it['place'], verb=it['verb'], right=it['right'], odds=o))
                return got
            up = lambda v: sum(o > p for o, p in zip(v, base))
            knob = run(False, 0)
            rand = [run(True, d) for d in range(args.seeds)]
            means = [sum(v) / len(v) for v in rand]
            every = [o for v in rand for o in v]
            out.append(f'| {layer} | {b} | {score(knob)} | {up(knob)}/{len(items)} | {score(every)} '
                       f'| {min(means):+.2f} to {max(means):+.2f} | {sum(map(up, rand)) / args.seeds:.1f}/{len(items)} |')
            print(out[-1], flush=True)
    save(rundir('beta'), rows, '\n'.join(out) + '\n')


# the event comes last, so no later passage token holds a clean copy of who did what
LEAD, TAIL = 'Early that cold morning,', 'beside the old wall.'


def split_items():
    out = []
    for verb, a, b in VERBS:
        for frame, filler in enumerate((f'{BEFORE} {AFTER}', f'{AFTER} {BEFORE}')):
            for x, y in ((a, b), (b, a)):
                event = f'{LEAD} the {x} {verb} the {y} {TAIL}'
                out.append(dict(verb=verb, frame=frame, filler=filler, event=event,
                                text=f'{filler} {event}', right=x, wrong=y))
    return out


def marks(q, item):
    """Token positions (inside the passage) where the event starts, and after each of its words."""
    words, start = item['event'].split(), len(q.enc(item['filler']))
    ends = [len(q.enc(f'{item["filler"]} ' + ' '.join(words[:i + 1]))) for i in range(len(words))]
    return start, ends


def cut_edit(start, cuts, stop):
    """Zoom each stretch between consecutive cuts to its own mean; leave the rest of the passage alone."""
    edges = [start, *cuts, stop]

    def f(x):
        y = x.clone()
        for s, t in zip(edges, edges[1:]):
            y[s:t] = contrast(x[s:t], 0)
        return y
    return f


def split(q, args):
    items, rows = split_items()[:args.limit or None], []
    words = items[0]['event'].split()
    first, second = len(LEAD.split()) + 1, len(LEAD.split()) + 4          # word index of each noun
    out = ['# cut the event sentence into two notes: does it matter whether the cut parts the two nouns?', ROLE_NOTE,
           f'Only the event sentence is edited. It comes last: "{LEAD} the A <verb> the B {TAIL}"\n',
           '| layer | cut after | nouns | tokens left/right | correct (mean log-odds) |', '|---|---|---|---|---|']
    for layer in args.layers:
        # None = untouched, -1 = whole event as one note, i = cut after word i
        for cut in [None, -1] + list(range(len(words) - 1)):
            new, sizes = [], []
            for it in items:
                start, ends = marks(q, it)
                stop = ends[-1]
                if cut is None:
                    edit = None
                else:
                    at = [] if cut < 0 else [ends[cut]]
                    edit = cut_edit(start, at, stop)
                    if at:
                        sizes.append((at[0] - start, stop - at[0]))
                new.append(dict(layer=layer, cut=cut, verb=it['verb'], frame=it['frame'], right=it['right'],
                                odds=odds(q, it, layer, edit)))
            rows += new
            if cut is None:
                label, nouns = 'no lens', '-'
            elif cut < 0:
                label, nouns = 'one note', 'together'
            else:
                w = words[cut]
                label = 'the first noun' if cut == first else 'the second noun' if cut == second else \
                    'the verb' if cut == first + 1 else f'"{w}" (word {cut + 1})'
                nouns = '**apart**' if first <= cut < second else 'together'
            size = '/'.join(f'{sum(c) / len(c):.1f}' for c in zip(*sizes)) if sizes else '-'
            out.append(f'| {layer} | {label} | {nouns} | {size} | {score([r["odds"] for r in new])} |')
            print(out[-1], flush=True)
    save(rundir('split'), rows, '\n'.join(out) + '\n')


# ------------------------------------------------------------------ page
def serve(q, port, open_browser=True):
    page = open(os.path.join(HERE, 'knob.html'), encoding='utf-8').read()
    sample = open(os.path.join(HERE, 'sample.txt'), encoding='utf-8').read().strip()
    page = page.replace('/*BOOT*/', 'window.BOOT=' + json.dumps(dict(sample=sample, layers=len(q.layers), ask=ASK)).replace('<', '\\u003c') + ';')

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, kind):
            data = body.encode()
            self.send_response(code)
            self.send_header('Content-Type', kind + '; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def local(self):
            return self.headers.get('Host', '').split(':')[0] in ('127.0.0.1', 'localhost')

        def do_GET(self):
            self.send(200, page, 'text/html') if self.local() else self.send(403, 'no', 'text/plain')

        def do_POST(self):
            if not self.local() or self.headers.get('Content-Type') != 'application/json':
                return self.send(403, 'no', 'text/plain')
            try:
                d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                layer = max(0, min(len(q.layers) - 1, int(d['layer'])))
                kw = dict(window=int(d['window']), sealed=bool(d['sealed']), ask=d['ask'] or ASK)
                with q.lock:
                    r = dict(knob=q.look(d['text'], layer, float(d['beta']), control=bool(d['control']), **kw),
                             base=q.look(d['text'], layer, 1.0, window=0, sealed=False, ask=kw['ask']))
                self.send(200, json.dumps(r), 'application/json')
            except Exception as e:
                self.send(400, str(e), 'text/plain')

    srv = ThreadingHTTPServer(('127.0.0.1', port), H)
    url = f'http://127.0.0.1:{port}'
    print(url)
    if open_browser:
        webbrowser.open(url)
    srv.serve_forever()


def load(name, device=None, dtype=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = getattr(torch, dtype) if dtype else torch.bfloat16 if device == 'cuda' else torch.float32
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation='sdpa').to(device).eval()
    return Qwen(model, tok, device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', nargs='?', default='serve', choices=['serve', 'sweep', 'swap', 'order', 'notes', 'beta', 'split'])
    p.add_argument('--model', default='Qwen/Qwen3-1.7B')
    p.add_argument('--device')
    p.add_argument('--dtype', choices=['bfloat16', 'float32'], help='default: bfloat16 on cuda, float32 on cpu')
    p.add_argument('--layer', type=int, default=14)
    p.add_argument('--layers', type=int, nargs='+', help='default: 2 7 11 14 19 24 (notes, beta, split: 7 11 14)')
    p.add_argument('--seeds', type=int, default=5, help='beta: number of random-control draws')
    p.add_argument('--window', type=int, default=0)
    p.add_argument('--text', default=os.path.join(HERE, 'sample.txt'))
    p.add_argument('--max-new', type=int, default=90)
    p.add_argument('--limit', type=int, default=0, help='swap: use only the first N items')
    p.add_argument('--port', type=int, default=8767)
    p.add_argument('--no-open', action='store_true')
    args = p.parse_args()
    args.layers = args.layers or ([7, 11, 14] if args.mode in ('notes', 'beta', 'split') else [2, 7, 11, 14, 19, 24])
    q = load(args.model, args.device, args.dtype)
    global DTYPE
    DTYPE = str(q.model.dtype)
    print(f'model {args.model} on {q.device}, {DTYPE}')
    if args.mode == 'serve':
        serve(q, args.port, not args.no_open)
    else:
        {'sweep': sweep, 'swap': swap, 'order': order, 'notes': notes, 'beta': beta, 'split': split}[args.mode](q, args)


if __name__ == '__main__':
    main()
