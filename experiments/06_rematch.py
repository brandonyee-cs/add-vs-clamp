import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from steer.common import *
from steer.directions import *
from steer.pipeline import Cell, secant_level, ensure_judged, side_effects, mean_of
from scoring.metrics import KLMeter
from scoring.judges import Judge

threads()
MAXIT = 2
todo = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
sets = load_sets()
for key, targets in todo.items():
    mname, concept = key.split("_", 1)
    path = ROOT / "results" / "cells" / f"{key}.json"
    c = json.loads(path.read_text())
    model, tok = load_lm(mname)
    pos, neg, _, _ = sets[concept]
    neutral = neutral_passages(tok, n=24)
    meter = KLMeter(model, neutral)
    d = make_direction(model, tok, c["layer"], pos, neg, neutral)
    assert abs(d["sigma"] - c["sigma"]) < 1e-4, "direction differs from the original run"
    jud = Judge(concept)
    cell = Cell(model, tok, mname, concept, c["layer"], d, c["prompts"], neutral, meter, max_new=24 if len(c["prompts"]) <= 100 else 32)
    cell.sweep = {"grid": [], "base_mean": 0}
    cell.targets_logit, cell.lv_add, cell.lv_clamp, cell.flags = c["targets_logit"], c["lv_add"], c["lv_clamp"], c["flags"]
    cell.runs = c["runs"]
    for i in targets:
        m_add = mean_of(cell, f"add_t{i}")
        for it in range(MAXIT):
            pts = [(r["level"], float(np.mean(r["q"]))) for r in cell.runs if r["kind"] == "clamp" and r["level"] is not None and r["level"] < 30]
            cur = min(pts, key=lambda p: abs(p[1] - m_add))
            if abs(cur[1] - m_add) <= 0.03:
                break
            lvn = secant_level([p[0] for p in pts], [p[1] for p in pts], m_add)
            if any(abs(lvn - p[0]) < 1e-3 for p in pts):
                break
            nm = f"clamp_{'de'[it]}{i}"
            cell.gen(nm, "clamp", lvn)
            ensure_judged(cell, jud)
            print(f"[{key}] target {i} {nm} level {lvn:.2f} mean {mean_of(cell, nm):.3f} (add {m_add:.3f})", flush=True)
        best = min([r for r in cell.runs if r["kind"] == "clamp" and r["level"] is not None and r["level"] < 30], key=lambda r: abs(np.mean(r["q"]) - m_add))
        c["final_clamp"][str(i)] = [best["name"], best["level"]]
    side_effects(cell)
    c["runs"] = [{k: v for k, v in r.items() if not k.startswith("_")} for r in cell.runs]
    c["rematch"] = {"targets": targets, "max_extra_corrections": MAXIT}
    path.write_text(json.dumps(c, indent=1, default=float))
    print(f"[{key}] saved", flush=True)
