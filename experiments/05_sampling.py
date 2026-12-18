import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from steer.common import *
from steer.directions import *
from steer.generate import generate
from steer.hooks import Edit
from scoring.judges import Judge
from scoring.stats import anova_split

threads()
cell = json.loads((ROOT / "results" / "cells" / "qwen_sentiment.json").read_text())
model, tok = load_lm("qwen")
d = torch.load(ROOT / "results" / "dirs" / "qwen_sentiment_L12.pt")
prompts = cell["prompts"]
jud = Judge("sentiment")
i = 1
la = cell["lv_add"][i]
lc = cell["final_clamp"][str(i)][1]
out = {"levels": {"add": la, "clamp": lc}, "seeds": 3}
for kind, lv in (("add", la), ("clamp", lc)):
    Q = []
    for seed in range(3):
        ed = Edit(kind, u=d["u"], mu=d["mu"], sigma=d["sigma"], level=lv)
        c = generate(model, tok, prompts, ed, 12, 32, sample=True, seed=seed)
        Q.append(jud(c))
        print(kind, seed, float(Q[-1].mean()), flush=True)
    Q = np.stack(Q, 1)
    between, within = anova_split(Q)
    out[kind] = {"q": Q.tolist(), "mean": float(Q.mean()), "between_var": between, "within_var": within, "total_std": float(Q.std()),
                 "per_seed_std": [float(Q[:, s].std(ddof=1)) for s in range(3)]}
dump(out, ROOT / "results" / "sampling.json")
print("DONE")
