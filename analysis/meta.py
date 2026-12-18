import json
from pathlib import Path
import numpy as np
from analysis.cells import load_cells, table, run
from scoring.stats import boot_ratio

ROOT = Path(__file__).resolve().parents[1]


def dl(ys, ses):
    ys, ses = np.asarray(ys), np.asarray(ses)
    w = 1 / ses ** 2
    mu_f = (w * ys).sum() / w.sum()
    Q = (w * (ys - mu_f) ** 2).sum()
    k = len(ys)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0.0
    ws = 1 / (ses ** 2 + tau2)
    mu = (ws * ys).sum() / ws.sum()
    se = np.sqrt(1 / ws.sum())
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return float(mu), float(se), float(tau2), float(I2), float(Q)


def pooled(rows, key_lo="ratio_lo", key_hi="ratio_hi", key="ratio"):
    by = {}
    for r in rows:
        y = np.log(r[key])
        se = (np.log(r[key_hi]) - np.log(r[key_lo])) / (2 * 1.96)
        by.setdefault(r["cell"], []).append((y, se))
    ys = [np.mean([a for a, _ in v]) for v in by.values()]
    ses = [np.mean([b for _, b in v]) for v in by.values()]
    mu, se, tau2, I2, Q = dl(ys, ses)
    return {"k_cells": len(ys), "ratio": float(np.exp(mu)), "ci95": [float(np.exp(mu - 1.96 * se)), float(np.exp(mu + 1.96 * se))],
            "ci90": [float(np.exp(mu - 1.645 * se)), float(np.exp(mu + 1.645 * se))], "tau2": tau2, "I2": I2}


def main():
    cells = load_cells()
    rows = table(cells)
    prim = [r for r in rows if r["matched"] and r["cell"] != "gpt2s_sentiment"]
    out = {"all_matched": pooled(prim)}
    out["qwen"] = pooled([r for r in prim if r["cell"].startswith("qwen")])
    out["gpt2"] = pooled([r for r in prim if r["cell"].startswith("gpt2")])
    for r in prim:
        r["ratio_l"], r["lo_l"], r["hi_l"] = r["ratio_logit"], r["ratio_logit_lo"], r["ratio_logit_hi"]
    out["all_matched_logit"] = pooled(prim, "lo_l", "hi_l", "ratio_l")
    # cross-judge on sentiment cells
    cj = []
    for cname, c in cells.items():
        if not cname.startswith(("qwen_sentiment", "qwen15_sentiment", "gpt2m_sentiment", "gpt2s_sentiment")):
            continue
        for i in range(3):
            a, cl = run(c, f"add_t{i}"), run(c, c["final_clamp"][str(i)][0])
            if a is None or cl is None or "q_x" not in a:
                continue
            qa, qc = np.array(a["q_x"]), np.array(cl["q_x"])
            qa0, qc0 = np.array(a["q"]), np.array(cl["q"])
            ratio, ci = boot_ratio(qc, qa, 4000)
            r0, ci0 = boot_ratio(qc0, qa0, 4000)
            cj.append({"cell": cname, "target": i, "ratio_primary": r0, "ci_primary": ci0, "ratio_cross": ratio, "ci_cross": ci,
                       "mean_add_cross": float(qa.mean()), "mean_clamp_cross": float(qc.mean()), "corr_judges": float(np.corrcoef(qa0, qa)[0, 1])})
    out["cross_judge"] = cj
    (ROOT / "results" / "meta.json").write_text(json.dumps(out, indent=1))
    for k in ("all_matched", "qwen", "gpt2", "all_matched_logit"):
        print(k, {a: (np.round(b, 3).tolist() if not isinstance(b, int) else b) for a, b in out[k].items()})
    for x in cj:
        print(x["cell"], x["target"], round(x["ratio_primary"], 2), round(x["ratio_cross"], 2), round(x["corr_judges"], 2))


if __name__ == "__main__":
    main()
