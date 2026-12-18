import numpy as np, torch
from .hooks import Edit
from scoring.metrics import last_logit_diff, KLMeter

GRID = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16]


def mk_edit(kind, d, level):
    return Edit(kind, u=d["u"], mu=d["mu"], sigma=d["sigma"], level=level)


def sweep(model, tok, concept, prompts, d, layer, neutral_ids, grid=GRID, kl=True, meter=None):
    meter = meter or KLMeter(model, neutral_ids)
    base = last_logit_diff(model, tok, prompts, concept)
    res = {"grid": grid, "base_mean": float(base.mean())}
    for kind in ("add", "clamp"):
        rows = []
        for lv in grid:
            ed = mk_edit(kind, d, lv)
            e = last_logit_diff(model, tok, prompts, concept, ed, layer) - base
            rows.append({"level": lv, "mean": float(e.mean()), "std": float(e.std(ddof=1)),
                         "kl": meter(mk_edit(kind, d, lv), layer) if kl else None,
                         "e": e.tolist()})
        res[kind] = rows
    return res


def mono(x):
    return np.maximum.accumulate(np.asarray(x))


def level_for_mean(rows, target):
    lv = np.array([r["level"] for r in rows])
    mn = mono([r["mean"] for r in rows])
    if target > mn[-1] or target < mn[0]:
        return None
    return float(np.interp(target, mn, lv))


def std_at(rows, level):
    return float(np.interp(level, [r["level"] for r in rows], [r["std"] for r in rows]))


def targets(res, fracs=(0.25, 0.5, 0.75), kl_cap=1.0):
    ok = [r for r in res["add"] if r["kl"] is not None and r["kl"] < kl_cap]
    top = max(r["mean"] for r in ok)
    return [f * top for f in fracs]
