import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
from scoring.stats import pitman_morgan, boot_ratio, boot_diff, tost_paired, mcnemar_exact, holm, paired_perm_ratio

ROOT = Path(__file__).resolve().parents[1]


def load_cells():
    return {p.stem: json.loads(p.read_text()) for p in sorted((ROOT / "results" / "cells").glob("*.json"))}


def run(cell, name):
    r = [x for x in cell["runs"] if x["name"] == name]
    return r[0] if r else None


def r2(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1] ** 2)


def table(cells, margin=0.03, B=4000):
    rows = []
    for cname, c in cells.items():
        sae = c.get("sae") is not None
        pp = np.array(c["pre_proj"])
        for i in range(3):
            a = run(c, f"add_t{i}" if not sae else f"add_t{i}") if True else None
            cn = c["final_clamp"][str(i)][0]
            cl = run(c, cn)
            a = run(c, f"add_t{i}")
            if a is None or cl is None:
                continue
            qa, qc = np.array(a["q"]), np.array(cl["q"])
            la, lc = np.array(a["qlogit"]), np.array(cl["qlogit"])
            ratio, ci = boot_ratio(qc, qa, B)
            ratio_l, ci_l = boot_ratio(lc, la, B)
            t, p = pitman_morgan(qc, qa)
            _, pp_one, pp_two = paired_perm_ratio(qc, qa)
            _, pl_one, pl_two = paired_perm_ratio(lc, la)
            dm, se, p_tost = tost_paired(qc, qa, margin)
            fa, fc = qa < 0.5, qc < 0.5
            b, cc, pm = mcnemar_exact(fc, fa)
            p10 = lambda x: float(np.percentile(x, 10))
            d10, ci10 = boot_diff(qc, qa, p10, B)
            rr = r2(pp, qa) if not sae else r2(pp, qa)
            rows.append(dict(cell=cname, target=i, mean_add=float(qa.mean()), mean_clamp=float(qc.mean()), mean_diff=dm, tost_p=p_tost, matched=bool(abs(dm) <= margin), perm_one=pp_one, perm_two=pp_two, perm_one_logit=pl_one, perm_two_logit=pl_two,
                             std_add=float(qa.std(ddof=1)), std_clamp=float(qc.std(ddof=1)), ratio=ratio, ratio_lo=ci[0], ratio_hi=ci[1],
                             ratio_logit=ratio_l, ratio_logit_lo=ci_l[0], ratio_logit_hi=ci_l[1], p_pm=p, p10_add=p10(qa), p10_clamp=p10(qc), p10_diff=d10, p10_lo=ci10[0], p10_hi=ci10[1],
                             fail_add=float(fa.mean()), fail_clamp=float(fc.mean()), mcnemar_p=pm, r2_add=rr, pred_ratio=float(np.sqrt(max(1 - rr, 0))),
                             r_pe_add=float(np.corrcoef(pp, qa)[0, 1]), r_pe_clamp=float(np.corrcoef(pp, qc)[0, 1]) if np.std(qc) > 0 else 0.0,
                             kl_add=a.get("kl"), kl_clamp=cl.get("kl"), d2_add=a["distinct2"], d2_clamp=cl["distinct2"], level_add=a["level"], level_clamp=cl["level"], clamp_name=cn, n=len(qa),
                             sae=sae))
    prim = [r for r in rows if r["matched"] and not (r["sae"] and "gpt2s" not in r["cell"])]
    pa = holm([r["perm_two"] for r in prim]) if prim else []
    for r, x in zip(prim, pa):
        r["p_holm"] = float(x)
    return rows


def controls(cells):
    rows = []
    for cname, c in cells.items():
        for i in range(3):
            for nm in (f"base", f"prompting", f"add_t{i}", f"clamp_t{i}", f"clamp_c{i}", f"own_t{i}", f"shuf_t{i}", "rand_add", "rand_clamp"):
                if nm in ("base", "prompting", "rand_add", "rand_clamp") and i != 1:
                    continue
                r = run(c, nm)
                if r is None:
                    continue
                q = np.array(r["q"])
                rows.append(dict(cell=cname, target=i, name=nm, mean=float(q.mean()), std=float(q.std(ddof=1)), p10=float(np.percentile(q, 10)),
                                 fail=float((q < 0.5).mean()), d2=r["distinct2"], nll=r["ppl_nll"], kl=r.get("kl")))
    return rows


if __name__ == "__main__":
    cells = load_cells()
    rows = table(cells)
    out = ROOT / "results" / "table_main.json"
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r["cell"], r["target"], f"mean {r['mean_add']:.3f}/{r['mean_clamp']:.3f} std {r['std_add']:.3f}/{r['std_clamp']:.3f} ratio {r['ratio']:.2f} [{r['ratio_lo']:.2f},{r['ratio_hi']:.2f}] pred {r['pred_ratio']:.2f} perm_two {r['perm_two']:.3g} perm_one {r['perm_one']:.3g} logit-ratio {r['ratio_logit']:.2f} p_holm {r.get('p_holm', float('nan')):.3g} matched {r['matched']}")
    (ROOT / "results" / "table_controls.json").write_text(json.dumps(controls(cells), indent=1))
