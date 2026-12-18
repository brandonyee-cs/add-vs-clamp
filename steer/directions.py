import numpy as np, torch, pandas as pd
from .common import ROOT, local, position_ids


def backbone(model):
    return model.transformer if hasattr(model, 'transformer') else model.model

SEED = 0


def cut(s, rng):
    w = s.split()
    return " ".join(w[:int(rng.integers(6, 11))])


def load_sets():
    rng = np.random.default_rng(SEED)
    out = {}
    d = local("stanfordnlp/sst2", True) / "data"
    tr = pd.read_parquet(d / "train-00000-of-00001.parquet")
    va = pd.read_parquet(d / "validation-00000-of-00001.parquet")
    tr = tr[tr.sentence.str.split().str.len().between(8, 30)]
    pos = tr[tr.label == 1].sample(100, random_state=SEED).sentence.str.strip().tolist()
    neg = tr[tr.label == 0].sample(100, random_state=SEED).sentence.str.strip().tolist()
    va = va[va.sentence.str.split().str.len() >= 10].sample(200, random_state=SEED)
    out["sentiment"] = (pos, neg, [cut(s, rng) for s in va.sentence.str.strip()], [int(x) for x in va.label])
    d = local("osyvokon/pavlick-formality-scores", True)
    tr = pd.read_csv(d / "train.csv")
    te = pd.read_csv(d / "test.csv")
    tr = tr[tr.sentence.str.split().str.len().between(6, 40)].sort_values("avg_score")
    te = te[te.sentence.str.split().str.len() >= 10]
    terc = pd.qcut(te.avg_score, 3, labels=False, duplicates="drop")
    pr = pd.concat([te[terc == t].sample(67 if t < 2 else 66, random_state=SEED) for t in range(3)]).sample(200, random_state=SEED)
    out["formality"] = (tr.sentence.tail(100).str.strip().tolist(), tr.sentence.head(100).str.strip().tolist(),
                        [cut(s, rng) for s in pr.sentence.str.strip()], [float(x) for x in pr.avg_score])
    d = local("fancyzhx/ag_news", True) / "data"
    tr = pd.read_parquet(d / "train-00000-of-00001.parquet")
    te = pd.read_parquet(d / "test-00000-of-00001.parquet")
    sp = tr[tr.label == 1].sample(100, random_state=SEED).text.str.strip().tolist()
    ot = tr[tr.label != 1].sample(100, random_state=SEED).text.str.strip().tolist()
    tt = pd.concat([te[te.label == 1].sample(50, random_state=SEED), te[te.label != 1].sample(150, random_state=SEED)]).sample(frac=1, random_state=SEED)
    out["sports"] = (sp, ot, [cut(s, rng) for s in tt.text.str.strip()], [int(x == 1) for x in tt.label])
    return out


def neutral_passages(tok, n=100, length=64):
    d = local("Salesforce/wikitext", True) / "wikitext-2-raw-v1"
    te = pd.read_parquet(d / "test-00000-of-00001.parquet").text
    lines = [t.strip() for t in te if len(t.strip()) > 300 and not t.strip().startswith("=")]
    np.random.default_rng(SEED).shuffle(lines)
    ids = []
    for t in lines:
        x = tok(t)["input_ids"]
        if len(x) >= length:
            ids.append(x[:length])
        if len(ids) == n:
            break
    return torch.tensor(ids)


@torch.no_grad()
def hidden_states(model, tok, texts, layer, bs=16):
    outs = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True)
        r = backbone(model)(**enc, position_ids=position_ids(enc["attention_mask"]), output_hidden_states=True)
        hs = r.hidden_states[layer + 1]
        for j in range(hs.shape[0]):
            outs.append(hs[j][enc["attention_mask"][j].bool()])
    return outs


@torch.no_grad()
def neutral_hidden(model, neutral_ids, layer):
    hs = []
    for i in range(0, neutral_ids.shape[0], 25):
        r = backbone(model)(input_ids=neutral_ids[i:i + 25], output_hidden_states=True)
        hs.append(r.hidden_states[layer + 1][:, 1:].reshape(-1, r.hidden_states[0].shape[-1]))
    return torch.cat(hs)


@torch.no_grad()
def make_direction(model, tok, layer, pos, neg, neutral_ids):
    def pole(texts):
        return torch.stack([h[1:].mean(0) for h in hidden_states(model, tok, texts, layer)]).mean(0)
    v = pole(pos) - pole(neg)
    u = v / v.norm()
    hs = neutral_hidden(model, neutral_ids, layer)
    mu = hs.mean(0)
    return {"u": u, "mu": mu, "sigma": ((hs - mu) @ u).std().item(), "v_norm": v.norm().item()}


def cached(name, concept, build, tag=""):
    p = ROOT / "results" / "dirs" / f"{name}_{concept}{tag}.pt"
    if p.exists():
        return torch.load(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = build()
    torch.save(d, p)
    return d
