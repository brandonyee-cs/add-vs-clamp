import sys, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from steer.common import *
from steer.directions import *
from steer.hooks import Edit
from steer.pipeline import *
from steer.sae import SAE
from scoring.metrics import KLMeter, pre_projection
from scoring.judges import Judge

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--concepts", nargs="+", default=CONCEPTS)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--n-other", type=int, default=100)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--layer", type=int)
ap.add_argument("--all-targets-controls", action="store_true")
ap.add_argument("--sae", action="store_true")
a = ap.parse_args()
threads()
mname = a.model
layer = a.layer if a.layer is not None else MODELS[mname]["layer"]
model, tok = load_lm(mname)
sets = load_sets()
neutral = neutral_passages(tok, n=24)
meter = KLMeter(model, neutral)
neu_h = neutral_hidden(model, neutral, layer)
judges = {}
log = print


def judge_for(concept):
    if concept not in judges:
        judges[concept] = (Judge(concept), Judge("sentiment_x") if concept == "sentiment" else None)
    return judges[concept]


def pick_sae_feature(sae, pos, neg):
    hp = torch.cat([h[1:] for h in hidden_states(model, tok, pos, layer)])
    hn = torch.cat([h[1:] for h in hidden_states(model, tok, neg, layer)])
    ap_, an_ = sae.encode(hp), sae.encode(hn)
    allf = torch.cat([ap_, an_])
    active = (allf > 0).float().mean(0) >= 0.05
    pooled = torch.sqrt((ap_.var(0) + an_.var(0)) / 2 + 1e-8)
    score = (ap_.mean(0) - an_.mean(0)) / pooled
    score[~active] = -1e9
    f = int(score.argmax())
    return f, float(allf[:, f].std()), float(score[f])


for concept in a.concepts:
    t0 = time.time()
    pos, neg, prompts, meta = sets[concept]
    n = a.n if (mname == "qwen" and concept == "sentiment") else a.n_other
    prompts = prompts[:n]
    d = make_direction(model, tok, layer, pos, neg, neutral)
    jud, jx = judge_for(concept)
    chat = False
    forms_list = [("add", "clamp")]
    sae = None
    if a.sae:
        sae = SAE()
        f, sf, sc = pick_sae_feature(sae, pos, neg)
        cos = float(torch.nn.functional.cosine_similarity(sae.W_dec[f], d["u"], dim=0))
        forms_list.append(("sae_add", "sae_clamp"))
        log(f"SAE feature {f} s_f={sf:.3f} score={sc:.2f} cos(d_f,u)={cos:.3f}")
    for forms in forms_list:
        sae_mode = forms[0].startswith("sae")
        tag = "_sae" if sae_mode else ""
        if sae_mode:
            def builder(kind, level, plev=None, dd=None, sae=sae, f=f, sf=sf):
                return Edit(kind, level=level, sae=sae, feat=f, feat_std=sf)
        else:
            builder = None
        cell = Cell(model, tok, mname, concept, layer, d, prompts, neutral, meter, kinds=forms, builder=builder, chat=chat, log=log, max_new=a.max_new)
        cell.calibrate()
        log(f"[{mname}/{concept}{tag}] calibrated targets {np.round(cell.targets_logit, 2)} add {np.round(cell.lv_add, 2)} clamp {np.round(cell.lv_clamp, 2)} flags {cell.flags} {time.time()-t0:.0f}s")
        ka, kc = forms
        cell.gen("base")
        if mname.startswith("qwen") and not sae_mode:
            cell.gen("prompting", prefix=PROMPTING[concept])
        for i in range(3):
            cell.gen(f"add_t{i}", ka, cell.lv_add[i])
            cell.gen(f"clamp_t{i}", kc, cell.lv_clamp[i])
        ensure_judged(cell, jud, jx)
        final_clamp = {}
        for i in range(3):
            m_add = mean_of(cell, f"add_t{i}")
            m_c = mean_of(cell, f"clamp_t{i}")
            final_clamp[i] = (f"clamp_t{i}", cell.lv_clamp[i])
            log(f"  target {i}: mean add {m_add:.3f} clamp {m_c:.3f}")
            if abs(m_add - m_c) > 0.03:
                pts = [(cell.lv_clamp[j], mean_of(cell, f"clamp_t{j}")) for j in range(3)]
                lvn = secant_level([p[0] for p in pts], [p[1] for p in pts], m_add)
                cell.gen(f"clamp_c{i}", kc, lvn)
                ensure_judged(cell, jud, jx)
                m2 = mean_of(cell, f"clamp_c{i}")
                log(f"  target {i}: corrected clamp level {lvn:.2f} -> mean {m2:.3f}")
                final_clamp[i] = (f"clamp_c{i}", lvn)
        ctrl_targets = range(3) if (a.all_targets_controls or (mname == "qwen" and concept == "sentiment")) else [1]
        if not sae_mode:
            rng = torch.Generator().manual_seed(0)
            g = torch.randn(d["u"].shape[0], generator=rng)
            g = g - (g @ d["u"]) * d["u"]
            g = g / g.norm()
            dd = {"u": g, "mu": d["mu"], "sigma": ((neu_h - d["mu"]) @ g).std().item(), "v_norm": 0.0}
            for i in ctrl_targets:
                k = final_clamp[i][1]
                plev = cell.prefill_levels(k)
                cell.gen(f"own_t{i}", "add", None, plev=plev)
                perm = torch.tensor(np.random.default_rng(0).permutation(len(plev)))
                cell.gen(f"shuf_t{i}", "add", None, plev=plev[perm])
            i = 1
            for nm, kind, lv in (("rand_add", "add", cell.lv_add[i]), ("rand_clamp", "clamp", final_clamp[i][1])):
                r = cell.gen(nm, kind, lv, dd=dd)
                r["_dd"] = dd
        ensure_judged(cell, jud, jx)
        side_effects(cell)
        pproj = pre_projection(model, tok, prompts, layer, d).tolist()
        dump_cell(cell, ROOT / "results" / "cells" / f"{mname}_{concept}{tag}.json",
                  {"final_clamp": {str(k): list(v) for k, v in final_clamp.items()}, "pre_proj": pproj, "meta": [x for x in meta[:n]],
                   "sae": ({"feature": f, "feat_std": sf, "score": sc, "cos_dec_u": cos} if sae_mode else None), "wall_s": time.time() - t0, "hardware": hardware()})
        log(f"[{mname}/{concept}{tag}] DONE {time.time()-t0:.0f}s")
