import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from scipy import stats
from steer.common import *
from steer.directions import *
from steer.hooks import Edit
from steer.sweep import mk_edit, level_for_mean, std_at, targets, sweep
from scoring.metrics import last_logit_diff, pre_projection, KLMeter

threads()
model, tok = load_lm("qwen")
sets = load_sets()
pos, neg, prompts, _ = sets["sentiment"]
neutral = neutral_passages(tok, n=24)
meter = KLMeter(model, neutral)
out = {}
L = 12
d = torch.load(ROOT / "results" / "dirs" / "qwen_sentiment_L12.pt")
base = last_logit_diff(model, tok, prompts, "sentiment")
kt = json.loads((ROOT / "results" / "killtest.json").read_text())["layers"]["12"]["targets"]
res = {}
for i, tg in enumerate(kt):
    ea = last_logit_diff(model, tok, prompts, "sentiment", mk_edit("add", d, tg["add_level"]), L) - base
    ec = last_logit_diff(model, tok, prompts, "sentiment", mk_edit("clamp", d, tg["clamp_level"]), L) - base
    res[i] = {"e_add": ea.tolist(), "e_clamp": ec.tolist()}
p_last = pre_projection(model, tok, prompts, L, d)
hs = hidden_states(model, tok, prompts, L)
p_mean = np.array([float(((h[1:] - d["mu"]) @ d["u"]).mean()) for h in hs])
ea = np.array(res[1]["e_add"])
def reg(X, y):
    X = np.column_stack([np.ones(len(y))] + X)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum())
out["gain"] = {"n": len(ea), "R2_last_proj": reg([p_last], ea), "R2_mean_proj": reg([p_mean], ea), "R2_base_LD": reg([base], ea), "R2_base_LD_and_last_proj": reg([base, p_last], ea),
               "spearman_base_LD": float(stats.spearmanr(base, ea)[0]), "r_last_proj": float(np.corrcoef(p_last, ea)[0, 1]), "r_mean_proj": float(np.corrcoef(p_mean, ea)[0, 1]),
               "cv_add_by_target": [float(np.std(res[i]["e_add"], ddof=1) / np.mean(res[i]["e_add"])) for i in range(3)],
               "cv_clamp_by_target": [float(np.std(res[i]["e_clamp"], ddof=1) / np.mean(res[i]["e_clamp"])) for i in range(3)]}
dump(out, ROOT / "results" / "extra_gain.json")
print("gain", out["gain"], flush=True)
# rank-4 subspace clamp
def pole_means(texts):
    return torch.stack([h[1:].mean(0) for h in hidden_states(model, tok, texts, L)])
D = pole_means(pos) - pole_means(neg)
U, S, Vt = torch.linalg.svd(D, full_matrices=False)
Q = Vt[:4].T.contiguous()
Q, _ = torch.linalg.qr(torch.cat([d["u"][:, None], Q], 1))
Q = Q[:, :4].contiguous()
sub = {"cos_u_in_span": float((Q.T @ d["u"]).norm())}
rows = []
for lv in [1, 2, 3, 4, 6, 8, 12, 16]:
    ed = Edit("subclamp", u=d["u"], mu=d["mu"], sigma=d["sigma"], level=lv, Q=Q)
    e = last_logit_diff(model, tok, prompts, "sentiment", ed, L) - base
    rows.append({"level": lv, "mean": float(e.mean()), "std": float(e.std(ddof=1)), "kl": meter(Edit("subclamp", u=d["u"], mu=d["mu"], sigma=d["sigma"], level=lv, Q=Q), L)})
sub["rows"] = rows
sub["match"] = []
for i, tg in enumerate(kt):
    lv = level_for_mean(rows, tg["target"])
    sub["match"].append({"target": tg["target"], "level": lv, "std_sub": std_at(rows, lv) if lv else None, "std_add": tg["std_add"], "std_clamp": tg["std_clamp"],
                         "ratio_sub_over_add": (std_at(rows, lv) / tg["std_add"]) if lv else None})
out["subclamp"] = sub
dump(out, ROOT / "results" / "extra_gain.json")
print("subclamp", sub["match"], flush=True)
# layer scan, reduced grid
scan = {}
for LL in [6, 9, 15, 18]:
    dl = cached("qwen", "sentiment", lambda: make_direction(model, tok, LL, pos, neg, neutral), tag=f"_L{LL}")
    r = sweep(model, tok, "sentiment", prompts[:100], dl, LL, neutral, grid=[1, 2, 3, 4, 6, 8, 12, 16], meter=meter)
    tg = targets(r)
    pl = pre_projection(model, tok, prompts[:100], LL, dl)
    rr = []
    for t in tg:
        la, lc = level_for_mean(r["add"], t), level_for_mean(r["clamp"], t)
        row = {"target": t, "add_level": la, "clamp_level": lc}
        if la is not None and lc is not None:
            row["ratio"] = std_at(r["clamp"], lc) / std_at(r["add"], la)
            i = int(np.argmin([abs(x["level"] - la) for x in r["add"]]))
            row["r_p_e"] = float(np.corrcoef(pl, np.array(r["add"][i]["e"]))[0, 1])
        rr.append(row)
    scan[LL] = {"top": max(x["mean"] for x in r["add"] if x["kl"] < 1), "targets": rr}
    out["layer_scan"] = scan
    dump(out, ROOT / "results" / "extra_gain.json")
    print("layer", LL, scan[LL], flush=True)
print("DONE")
