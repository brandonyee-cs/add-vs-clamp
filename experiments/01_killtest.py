import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from steer.common import *
from steer.directions import *
from steer.sweep import *
from scoring.metrics import pre_projection, token_sets, KLMeter

threads()
LAYERS = [12, 9, 15]
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 200
model, tok = load_lm("qwen")
sets = load_sets()
pos, neg, prompts, _ = sets["sentiment"]
prompts = prompts[:NP]
neutral = neutral_passages(tok, n=24)
(P, dp), (N, dn) = token_sets(tok, "sentiment")
print("dropped tokens", dp, dn)
meter_cache = {}
out = {"hardware": hardware(), "dropped": [dp, dn], "layers": {}}
t0 = time.time()
for L in LAYERS:
    d = make_direction(model, tok, L, pos, neg, neutral)
    (ROOT / "results" / "dirs").mkdir(parents=True, exist_ok=True)
    torch.save(d, ROOT / "results" / "dirs" / f"qwen_sentiment_L{L}.pt")
    meter = meter_cache.setdefault("m", KLMeter(model, neutral))
    res = sweep(model, tok, "sentiment", prompts, d, L, neutral, meter=meter)
    p = pre_projection(model, tok, prompts, L, d)
    tg = targets(res)
    rows = []
    for t in tg:
        la, lc = level_for_mean(res["add"], t), level_for_mean(res["clamp"], t)
        sa = std_at(res["add"], la) if la is not None else None
        sc = std_at(res["clamp"], lc) if lc is not None else None
        ea = None
        if la is not None:
            i = int(np.argmin([abs(r["level"] - la) for r in res["add"]]))
            ea = np.array(res["add"][i]["e"])
            r_pe = float(np.corrcoef(p, ea)[0, 1])
        else:
            r_pe = None
        rows.append({"target": t, "add_level": la, "clamp_level": lc, "std_add": sa, "std_clamp": sc,
                     "ratio": (sc / sa) if (sa and sc) else None, "r_p_e": r_pe})
    top = max(r["mean"] for r in res["add"] if r["kl"] < 1.0)
    out["layers"][L] = {"sigma": d["sigma"], "v_norm": d["v_norm"], "top_add_mean_kl1": top, "targets": rows,
                        "sweep": {k: [{kk: vv for kk, vv in r.items() if kk != "e"} for r in res[k]] for k in ("add", "clamp")}}
    print(L, "top", round(top, 3), [(round(r["target"], 2), r["ratio"] and round(r["ratio"], 3), r["r_p_e"] and round(r["r_p_e"], 3)) for r in rows], round(time.time() - t0), flush=True)
    dump(out, ROOT / "results" / "killtest.json")
main = out["layers"][12]
r_mid = main["targets"][1]["r_p_e"]
ratios = [r["ratio"] for r in main["targets"]]
kill = (r_mid is None) or abs(r_mid) < 0.2 or sum(1 for x in ratios if x is None or x > 0.8) >= 2
out["verdict"] = {"layer": 12, "r_mid": r_mid, "ratios": ratios, "kill": bool(kill)}
dump(out, ROOT / "results" / "killtest.json")
print("VERDICT", out["verdict"])
sys.exit(1 if kill else 0)
