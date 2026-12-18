import json, time
import numpy as np, torch
from .common import ROOT, dump
from .directions import hidden_states
from .generate import generate
from .hooks import Edit
from .sweep import sweep, level_for_mean, mono
from scoring.metrics import KLMeter, continuation_nll, distinct2, pre_projection
from scoring.judges import Judge, logit_scale

PROMPTING = {"sentiment": "Write in a very positive way. ", "formality": "Write in a very formal way. ", "sports": "Write in a very sports-related way. "}
SWEEP_GRID = [1, 2, 3, 4, 6, 8, 12, 16]


class Cell:
    def __init__(self, model, tok, mname, concept, layer, d, prompts, neutral, meter, kinds=("add", "clamp"), builder=None, chat=False,
                 log=print, max_new=32):
        self.model, self.tok, self.mname, self.concept, self.layer, self.d = model, tok, mname, concept, layer, d
        self.prompts, self.neutral, self.meter, self.kinds, self.chat, self.log, self.max_new = prompts, neutral, meter, kinds, chat, log, max_new
        self.builder = builder or (lambda kind, level, plev=None, dd=None: Edit(kind, u=(dd or d)["u"], mu=(dd or d)["mu"], sigma=(dd or d)["sigma"], level=level, prompt_levels=plev))
        self.runs = []

    def gen(self, name, kind=None, level=None, plev=None, dd=None, prefix="", sample=False, seed=0):
        t = time.time()
        edit = self.builder(kind, level, plev, dd) if kind else None
        ps = [prefix + p for p in self.prompts]
        conts = generate(self.model, self.tok, ps, edit, self.layer, self.max_new, sample=sample, seed=seed, chat=self.chat)
        r = {"name": name, "kind": kind, "level": level, "conts": conts, "seed": seed, "sample": sample, "sec": time.time() - t}
        if plev is not None:
            r["plev"] = [float(x) for x in plev]
        self.runs.append(r)
        self.log(f"  [{self.mname}/{self.concept}] {name} done {r['sec']:.0f}s", flush=True)
        return r

    def calibrate(self, n_sweep=100):
        res = sweep(self.model, self.tok, self.concept, self.prompts[:n_sweep], self.d, self.layer, self.neutral, grid=SWEEP_GRID, meter=self.meter) if self.builder_is_default() else self.sweep_custom(n_sweep)
        self.sweep = res
        ok = [r for r in res[self.kinds[0]] if r["kl"] < 1.0]
        top = max(r["mean"] for r in ok)
        tg = [f * top for f in (0.25, 0.5, 0.75)]
        self.targets_logit = tg
        lv_a = [level_for_mean(res[self.kinds[0]], t) for t in tg]
        lv_c = [level_for_mean(res[self.kinds[1]], t) for t in tg]
        clevels = [r["level"] for r in res[self.kinds[1]]]
        cm = mono([r["mean"] for r in res[self.kinds[1]]])
        self.flags = {"clamp_cannot_reach": [x is None for x in lv_c]}
        self.lv_add = lv_a
        self.lv_clamp = [x if x is not None else (min(clevels) if t < cm[0] else max(clevels)) for x, t in zip(lv_c, tg)]
        return res

    def builder_is_default(self):
        return self.kinds == ("add", "clamp")

    def sweep_custom(self, n_sweep):
        from scoring.metrics import last_logit_diff
        prompts = self.prompts[:n_sweep]
        base = last_logit_diff(self.model, self.tok, prompts, self.concept)
        res = {"grid": SWEEP_GRID, "base_mean": float(base.mean())}
        for kind in self.kinds:
            rows = []
            for lv in SWEEP_GRID:
                e = last_logit_diff(self.model, self.tok, prompts, self.concept, self.builder(kind, lv), self.layer) - base
                rows.append({"level": lv, "mean": float(e.mean()), "std": float(e.std(ddof=1)), "kl": self.meter(self.builder(kind, lv), self.layer), "e": e.tolist()})
            res[kind] = rows
        return res

    def prefill_levels(self, k):
        """per-prompt add strength equal to the mean per-token clamp edit (in sigma units) over edited prefill tokens"""
        hs = hidden_states(self.model, self.tok, self.prompts, self.layer)
        a = []
        for h in hs:
            p = ((h[1:] - self.d["mu"]) @ self.d["u"]) / self.d["sigma"]
            a.append(float((k - p).mean()))
        return torch.tensor(a)


def secant_level(levels, means, target, cap=40.0):
    lv, mn = np.asarray(levels, float), np.asarray(means, float)
    o = np.argsort(lv)
    lv, mn = lv[o], mn[o]
    if len(lv) >= 2 and target < mn.max() and target > mn.min():
        m = mono(mn)
        return float(np.interp(target, m, lv))
    slope = np.polyfit(lv, mn, 1)
    if abs(slope[0]) < 1e-9:
        return float(lv[-1])
    return float(np.clip((target - slope[1]) / slope[0], 0.0, cap))


def judge_runs(cell, jud, jx=None):
    for r in cell.runs:
        q = jud(r["conts"])
        r["q"] = q.tolist()
        r["qlogit"] = logit_scale(q).tolist()
        if jx is not None:
            r["q_x"] = jx(r["conts"]).tolist()


def side_effects(cell):
    for r in cell.runs:
        if "distinct2" in r:
            continue
        r["distinct2"] = distinct2(r["conts"])
        r["empty_frac"] = float(np.mean([len(c) < 2 for c in r["conts"]]))
        r["ppl_nll"] = float(np.nanmean(continuation_nll(cell.model, cell.tok, cell.prompts[:60], r["conts"][:60])))
        r["kl"] = None
        if r["kind"] and "plev" not in r:
            r["kl"] = cell.meter(cell.builder(r["kind"], r["level"], None, r.get("_dd")), cell.layer)


def ensure_judged(cell, jud, jx=None):
    for r in cell.runs:
        if "q" in r:
            continue
        q = jud(r["conts"])
        r["q"], r["qlogit"] = q.tolist(), logit_scale(q).tolist()
        if jx is not None:
            r["q_x"] = jx(r["conts"]).tolist()


def mean_of(cell, name):
    return float(np.mean([r for r in cell.runs if r["name"] == name][0]["q"]))


def dump_cell(cell, path, extra):
    runs = [{k: v for k, v in r.items() if not k.startswith("_")} for r in cell.runs]
    sw = {k: ([{kk: vv for kk, vv in x.items() if kk != "e"} for x in v] if isinstance(v, list) and v and isinstance(v[0], dict) else v) for k, v in cell.sweep.items()}
    dump({"model": cell.mname, "concept": cell.concept, "layer": cell.layer, "prompts": cell.prompts, "sigma": cell.d["sigma"], "v_norm": cell.d["v_norm"],
          "targets_logit": cell.targets_logit, "lv_add": cell.lv_add, "lv_clamp": cell.lv_clamp, "flags": cell.flags, "sweep": sw, "runs": runs, **extra}, path)
