import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from steer.common import *
from steer.directions import *
from steer.sweep import level_for_mean, std_at, targets, sweep
from scoring.metrics import pre_projection, KLMeter

threads()
model, tok = load_lm("qwen")
pos, neg, prompts, _ = load_sets()["sentiment"]
neutral = neutral_passages(tok, n=24)
meter = KLMeter(model, neutral)
LL = 18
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
g = json.loads((ROOT / "results" / "extra_gain.json").read_text())
g.setdefault("layer_scan", {})["18"] = {"top": max(x["mean"] for x in r["add"] if x["kl"] < 1), "targets": rr}
dump(g, ROOT / "results" / "extra_gain.json")
print("layer 18", g["layer_scan"]["18"])
