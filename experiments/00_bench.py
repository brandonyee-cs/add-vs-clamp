import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from steer.common import *
from steer.generate import generate
from steer.directions import load_sets
threads()
sets = load_sets()
for k, v in sets.items():
    print(k, len(v[0]), len(v[1]), len(v[2]), v[2][:2])
out = {"hardware": hardware()}
for name in ["qwen", "gpt2m"]:
    model, tok = load_lm(name)
    pr = sets["sentiment"][2][:32]
    t = time.time()
    c = generate(model, tok, pr, max_new=32)
    dt = time.time() - t
    out[name] = {"tok_per_s": 32 * 32 / dt, "wall": dt, "sample": c[:6]}
    print(name, out[name]["tok_per_s"], c[:6])
    if name == "qwen":
        c2 = generate(model, tok, pr, max_new=32, chat=True)
        out["qwen_chat_sample"] = c2[:6]
        out["qwen_raw_empty_frac"] = sum(1 for x in c if len(x) < 3) / len(c)
        print("chat", c2[:6])
dump(out, ROOT / "results" / "bench.json")
