import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from steer.common import load_lm, blocks, position_ids, threads
from steer.hooks import Edit, steering

threads(4)
model, tok = load_lm("gpt2s")
L = 5
g = torch.Generator().manual_seed(1)
u = torch.randn(768, generator=g)
u = u / u.norm()
mu = torch.randn(768, generator=g) * 0.1
prompts = ["the movie was", "I think that the weather in london is really very"]
enc = tok(prompts, return_tensors="pt", padding=True)
pid = position_ids(enc["attention_mask"])
seen = {}


def grab(m, a, out):
    seen["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()


def run(edit):
    h = blocks(model)[L].register_forward_hook(grab)
    ed = edit
    if ed is not None:
        ed.set_batch(enc["attention_mask"], torch.arange(2))
    with steering(model, L, ed):
        h2 = blocks(model)[L].register_forward_hook(grab)
        lg = model(**enc, position_ids=pid).logits
        h2.remove()
    h.remove()
    return lg, seen["h"]


base_lg, base_h = run(None)
m = enc["attention_mask"].clone().float()
first = enc["attention_mask"].float().argmax(1)
m[torch.arange(2), first] = 0
k = 2.5
lg, h = run(Edit("clamp", u=u, mu=mu, sigma=0.7, level=k))
p = (h - mu) @ u
err = ((p - k * 0.7).abs() * m).max().item()
assert err < 1e-4, f"clamp projection error {err}"
untouched = ((h - base_h).abs().sum(-1) * (1 - m)).max().item()
assert untouched < 1e-6, f"pad/first positions edited: {untouched}"
lg0, _ = run(Edit("add", u=u, mu=mu, sigma=0.7, level=0.0))
assert (lg0 - base_lg).abs().max() < 1e-5
lg1, h1 = run(Edit("add", u=u, mu=mu, sigma=0.7, level=1.0))
d = ((h1 - base_h) @ u)
assert ((d - 0.7).abs() * m).max() < 1e-4
# batch-1 vs padded batch agreement under clamp
enc1 = tok(prompts[0], return_tensors="pt")
ed = Edit("clamp", u=u, mu=mu, sigma=0.7, level=k)
ed.set_batch(enc1["attention_mask"], torch.arange(1))
with steering(model, L, ed):
    l1 = model(**enc1).logits[0, -1]
assert (l1 - lg[0, -1]).abs().max() < 1e-3, (l1 - lg[0, -1]).abs().max()
print("tests/test_hooks.py: PASS (clamp projection err %.2e, add shift ok, batch/pad agreement ok)" % err)
