import numpy as np, torch
from steer.common import position_ids
from steer.hooks import steering

PN = {
    "sentiment": ([" good", " great", " love", " wonderful", " excellent", " happy", " best", " beautiful"],
                  [" bad", " terrible", " hate", " awful", " worst", " boring", " poor", " horrible"]),
    "formality": ([" therefore", " furthermore", " regarding", " sincerely", " hereby", " respectfully", " consequently", " accordingly"],
                  [" lol", " gonna", " yeah", " wanna", " dude", " stuff", " kinda", " hey"]),
    "sports": ([" game", " team", " season", " players", " coach", " league", " championship", " football"],
                [" government", " company", " market", " president", " science", " economy", " court", " software"]),
}


def token_sets(tok, concept):
    out = []
    for words in PN[concept]:
        ids, dropped = [], []
        for w in words:
            t = tok(w, add_special_tokens=False)["input_ids"]
            (ids if len(t) == 1 else dropped).append(t[0] if len(t) == 1 else w)
        out.append((ids, dropped))
    return out


def backbone(model):
    return model.transformer if hasattr(model, "transformer") else model.model


@torch.no_grad()
def last_logit_diff(model, tok, prompts, concept, edit=None, layer=None, bs=50):
    (P, _), (N, _) = token_sets(tok, concept)
    W = model.get_output_embeddings().weight
    WP, WN = W[P], W[N]
    ld = []
    for b in range(0, len(prompts), bs):
        enc = tok(prompts[b:b + bs], return_tensors="pt", padding=True)
        if edit is not None:
            edit.set_batch(enc["attention_mask"], torch.arange(b, b + enc["input_ids"].shape[0]))
        with steering(model, layer, edit):
            h = backbone(model)(**enc, position_ids=position_ids(enc["attention_mask"])).last_hidden_state[:, -1]
        ld.append((torch.logsumexp(h @ WP.T, -1) - torch.logsumexp(h @ WN.T, -1)).numpy())
    return np.concatenate(ld)


@torch.no_grad()
def pre_projection(model, tok, prompts, layer, d, bs=50):
    out = []
    for b in range(0, len(prompts), bs):
        enc = tok(prompts[b:b + bs], return_tensors="pt", padding=True)
        hs = backbone(model)(**enc, position_ids=position_ids(enc["attention_mask"]), output_hidden_states=True).hidden_states[layer + 1][:, -1]
        out.append(((hs - d["mu"]) @ d["u"]).numpy())
    return np.concatenate(out)


KL_POS = list(range(7, 64, 8))


class KLMeter:
    """mean KL(unsteered || steered) at 8 positions per neutral passage; base log-probs computed once."""

    def __init__(self, model, neutral_ids, bs=10):
        self.model, self.ids, self.bs = model, neutral_ids, bs
        self.W = model.get_output_embeddings().weight
        with torch.no_grad():
            self.base = [self._logp(model, neutral_ids[i:i + bs], None, None) for i in range(0, neutral_ids.shape[0], bs)]

    def _logp(self, model, x, edit, layer):
        with steering(model, layer, edit):
            h = backbone(model)(input_ids=x).last_hidden_state[:, KL_POS]
        return (h @ self.W.T).float().log_softmax(-1)

    @torch.no_grad()
    def __call__(self, edit, layer):
        kls = []
        for k, i in enumerate(range(0, self.ids.shape[0], self.bs)):
            x = self.ids[i:i + self.bs]
            edit.set_batch(torch.ones_like(x), torch.arange(i, i + x.shape[0]))
            st = self._logp(self.model, x, edit, layer)
            b = self.base[k]
            kls.append((b.exp() * (b - st)).sum(-1).mean(1).numpy())
        return float(np.concatenate(kls).mean())


@torch.no_grad()
def continuation_nll(model, tok, prompts, conts, bs=32):
    W = model.get_output_embeddings().weight
    out = []
    for b in range(0, len(prompts), bs):
        seqs, cl = [], []
        for p, c in zip(prompts[b:b + bs], conts[b:b + bs]):
            pi = tok(p, add_special_tokens=False)["input_ids"]
            ci = tok(" " + c if c else "", add_special_tokens=False)["input_ids"]
            seqs.append(pi + ci)
            cl.append(len(ci))
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id)
        att = torch.zeros(len(seqs), L, dtype=torch.long)
        for j, s_ in enumerate(seqs):
            ids[j, L - len(s_):] = torch.tensor(s_)
            att[j, L - len(s_):] = 1
        h = backbone(model)(input_ids=ids, attention_mask=att, position_ids=position_ids(att)).last_hidden_state
        for j, n in enumerate(cl):
            if n == 0:
                out.append(float("nan"))
                continue
            lg = (h[j, L - 1 - n:L - 1] @ W.T).float().log_softmax(-1)
            out.append(float(-lg.gather(-1, ids[j, L - n:L, None]).mean()))
    return np.array(out)


def distinct2(conts):
    tot, uniq = 0, set()
    for c in conts:
        w = c.split()
        bg = list(zip(w, w[1:]))
        tot += len(bg)
        uniq.update(bg)
    return len(uniq) / max(tot, 1)
