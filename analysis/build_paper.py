import json, re
from pathlib import Path
import numpy as np
from analysis.cells import load_cells, table, run
from analysis.meta import pooled
from scoring.stats import holm
from analysis import make_paper as mp
from analysis import text_a as T

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


def f(x, d=2):
    x = 0.0 if abs(x) < 0.5 * 10 ** (-d) else x
    return f"{x:.{d}f}"


def pfmt(p):
    return f"{p:.3f}" if p >= 0.001 else f"{p:.0e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}$" if False else f"{p:.4f}"


def main():
    cells = load_cells()
    rows, F, N = mp.build(cells)
    order = ["qwen_sentiment", "qwen_formality", "qwen_sports", "qwen15_sentiment", "gpt2m_sentiment", "gpt2m_formality", "gpt2m_sports", "gpt2s_sentiment", "gpt2s_sentiment_sae"]
    rows = sorted(rows, key=lambda r: (order.index(r["cell"]), r["target"]))
    prim = [r for r in rows if r["matched"] and r["cell"] != "gpt2s_sentiment"]
    # Holm over the stated family of matched comparisons (the plain-direction GPT-2 small rows are outside it)
    for r_, x in zip(prim, holm([r_["perm_two"] for r_ in prim])):
        r_["p_holm"] = float(x)
    for r_ in rows:
        if r_["cell"] == "gpt2s_sentiment":
            r_.pop("p_holm", None)
    share = lambda q: float(np.mean((q < 0.1) | (q > 0.9)))
    for r_ in prim:
        c_ = cells[r_["cell"]]
        qa_, qc_ = np.array(run(c_, f"add_t{r_['target']}")["q"]), np.array(run(c_, r_["clamp_name"])["q"])
        r_["sat"] = min(share(qa_), share(qc_))
        ma_, mc_ = qa_.mean(), qc_.mean()
        r_["implied"] = float(np.sqrt(mc_ * (1 - mc_)) / np.sqrt(ma_ * (1 - ma_)))
    SAT = 0.88
    sat_rows = [r_ for r_ in prim if r_["sat"] >= SAT]
    N["sat_thr"] = f"{100 * SAT:.0f}"
    N["n_sat"] = str(len(sat_rows))
    N["n_unsat"] = str(len(prim) - len(sat_rows))
    N["unsat_max"] = f"{100 * max(r_['sat'] for r_ in prim if r_['sat'] < SAT):.0f}"
    N["sat_min"] = f"{100 * min(r_['sat'] for r_ in sat_rows):.0f}"
    lo_, ob_ = np.log([r_["implied"] for r_ in prim]), np.log([r_["ratio"] for r_ in prim])
    N["imp_corr"] = f(float(np.corrcoef(lo_, ob_)[0, 1]))
    res_ = np.exp(ob_ - lo_)
    N["imp_close"] = str(int(np.sum((res_ >= 0.97) & (res_ <= 1.03))))
    N["tol_ratio_shift"] = "0"
    form_ = [r_ for r_ in prim if "formality" in r_["cell"]]
    N["form_qwen"] = ", ".join(f(r_["ratio"]) for r_ in form_ if r_["cell"].startswith("qwen"))
    N["form_gpt"] = ", ".join(f(r_["ratio"]) for r_ in form_ if r_["cell"].startswith("gpt2"))
    chg = []
    for r_ in form_:
        if r_["cell"].startswith("qwen"):
            c_ = cells[r_["cell"]]
            qb_ = np.array(run(c_, "base")["q"]); qa_ = np.array(run(c_, f"add_t{r_['target']}")["q"]); qc_ = np.array(run(c_, r_["clamp_name"])["q"])
            chg.append(np.std(qc_ - qb_, ddof=1) / np.std(qa_ - qb_, ddof=1))
    N["form_qwen_chg"] = ", ".join(f(x) for x in chg)
    fp = pooled(form_)
    N["pool_form"], N["pool_form_lo"], N["pool_form_hi"] = f(fp["ratio"], 3), f(fp["ci95"][0], 3), f(fp["ci95"][1], 3)
    shifts = []
    for r_ in form_:
        c_ = cells[r_["cell"]]
        shifts.append(abs(np.array(run(c_, f"add_t{r_['target']}")["q"]).mean() - np.array(run(c_, "base")["q"]).mean()))
    N["form_shift_lo"], N["form_shift_hi"] = f(min(shifts)), f(max(shifts))
    cjs = []
    for cn_ in ("qwen_sentiment", "qwen15_sentiment", "gpt2m_sentiment", "gpt2s_sentiment_sae"):
        if cn_ in cells:
            for i_ in range(3):
                a_ = run(cells[cn_], f"add_t{i_}")
                if a_ is not None and "q_x" in a_:
                    cjs.append(min(share(np.array(a_["q_x"])), share(np.array(run(cells[cn_], cells[cn_]["final_clamp"][str(i_)][0])["q_x"]))) if run(cells[cn_], cells[cn_]["final_clamp"][str(i_)][0]) is not None and "q_x" in run(cells[cn_], cells[cn_]["final_clamp"][str(i_)][0]) else share(np.array(a_["q_x"])))
    N["cj_sat_lo"], N["cj_sat_hi"] = f(min(cjs) * 100, 0), f(max(cjs) * 100, 0)
    N["form_qwen_p"] = ", ".join(f(r_["perm_two"], 2) for r_ in form_ if r_["cell"].startswith("qwen"))
    N["form_qwen_lo"] = f(form_[0]["ratio_lo"]) if form_[0]["cell"].startswith("qwen") else ""
    N["n_late"] = str(sum(r_["clamp_name"][6] in "de" for r_ in prim))
    N["pred_lo"], N["pred_hi"] = f(min(r_["pred_ratio"] for r_ in prim)), f(max(r_["pred_ratio"] for r_ in prim))
    sp_ = [r_["pred_ratio"] for r_ in prim if "sports" in r_["cell"]]
    N["pred_sp_lo"], N["pred_sp_hi"] = f(min(sp_)), f(max(sp_))
    nos = pooled([r_ for r_ in prim if "sae" not in r_["cell"]])
    N["pool_nosae_lo"], N["pool_nosae_hi"], N["pool_nosae"] = f(nos["ci95"][0], 3), f(nos["ci95"][1], 3), f(nos["ratio"], 3)
    byc = {}
    for r_ in prim:
        byc.setdefault(r_["cell"], []).append((np.log(r_["ratio_hi"]) - np.log(r_["ratio_lo"])) / (2 * 1.96))
    w_ = {k: 1 / np.mean(v) ** 2 for k, v in byc.items()}
    N["w_sae"] = f"{100 * w_['gpt2s_sentiment_sae'] / sum(w_.values()):.0f}"
    N["w_top3"] = f"{100 * sum(sorted(w_.values())[-3:]) / sum(w_.values()):.0f}"
    # outcome as the change from the unsteered score, per row
    from scoring.stats import paired_perm_ratio
    for r_ in prim:
        c_ = cells[r_["cell"]]
        qb_ = np.array(run(c_, "base")["q"]); qa_ = np.array(run(c_, f"add_t{r_['target']}")["q"]); qc_ = np.array(run(c_, r_["clamp_name"])["q"])
        r_["chg_ratio"] = float(np.std(qc_ - qb_, ddof=1) / np.std(qa_ - qb_, ddof=1))
        r_["chg_p"] = paired_perm_ratio(qc_ - qb_, qa_ - qb_)[2]
    for r_, x in zip(prim, holm([r_["chg_p"] for r_ in prim])):
        r_["chg_holm"] = float(x)
    chg_all = [r_["chg_ratio"] for r_ in prim]
    N["chg_med"] = f(float(np.median(chg_all)))
    N["chg_lt1"] = str(sum(x < 1 for x in chg_all))
    N["chg_switch"] = str(sum((r_["chg_ratio"] < 1) != (r_["ratio"] < 1) for r_ in prim))
    N["chg_holm_min"] = f(min(r_["chg_holm"] for r_ in prim), 2)
    N["chg_lo"], N["chg_hi"] = f(min(chg_all)), f(max(chg_all))
    # logit-difference calibration sweeps (first 100 prompts, per-prompt next-token effect), interpolated at the stored targets
    def lvl_for_mean(rows_, target):
        lv = np.array([x["level"] for x in rows_]); mn = np.maximum.accumulate(np.array([x["mean"] for x in rows_]))
        if target > mn[-1] or target < mn[0]:
            return None
        return float(np.interp(target, mn, lv))
    def sd_at(rows_, level):
        return float(np.interp(level, [x["level"] for x in rows_], [x["std"] for x in rows_]))
    lg_rows, lg_by_t, lg_all = [], {0: [], 1: [], 2: []}, []
    for cname_ in order:
        if cname_ not in cells or cname_ == "gpt2s_sentiment":
            continue
        c_ = cells[cname_]; sw_ = c_["sweep"]; cs = []
        for i_, t_ in enumerate(c_["targets_logit"]):
            ka_, kc_ = ("sae_add", "sae_clamp") if "sae_add" in sw_ else ("add", "clamp")
            la_, lc_ = lvl_for_mean(sw_[ka_], t_), lvl_for_mean(sw_[kc_], t_)
            if la_ is None or lc_ is None:
                cs.append("n/a"); continue
            rr_ = sd_at(sw_[kc_], lc_) / sd_at(sw_[ka_], la_)
            cs.append(f(rr_)); lg_by_t[i_].append(rr_); lg_all.append(rr_)
        lg_rows.append(f"{mp.NICE[cname_]} & " + " & ".join(cs) + " \\\\")
    F["table_logit"] = "\n".join(lg_rows)
    N["logit_n_eval"], N["logit_n_gt1"] = str(len(lg_all)), str(sum(x > 1 for x in lg_all))
    N["logit_near1"] = str(sum(abs(x - 1) <= 0.03 for x in lg_all))
    for i_, k_ in enumerate(("25", "50", "75")):
        N[f"logit_med{k_}"] = f(float(np.median(lg_by_t[i_]))) if lg_by_t[i_] else "n/a"
    N["n_cells"] = str(len({r["cell"] for r in rows if r["cell"] != "gpt2s_sentiment"}))
    N["n_prim"] = str(len(prim))
    N["n_unmatched"] = str(len([r for r in rows if not r["matched"]]))
    N["n_rows"] = str(len(rows))
    rat = [r["ratio"] for r in prim]
    N["unmatched_cells"] = ", ".join(sorted({mp.NICE[r["cell"]] for r in rows if not r["matched"]})) or "none"
    N["ratio_lo"], N["ratio_hi"], N["ratio_med"] = f(min(rat)), f(max(rat)), f(np.median(rat))
    N["med_qwen"] = f(np.median([r["ratio"] for r in prim if r["cell"].startswith("qwen")]))
    N["med_gpt"] = f(np.median([r["ratio"] for r in prim if r["cell"].startswith("gpt2")]))
    N["n_lt1"] = str(sum(x < 1 for x in rat))
    N["n_rows"] = str(len(rat))
    N["p_min"] = f(min(r["perm_two"] for r in prim), 3)
    N["p_holm_min"] = f(min(r["p_holm"] for r in prim), 2)
    # tables
    lines = []
    for r in rows:
        p = r.get("p_holm")
        ps = f"{p:.2f}" if p is not None else f"[{r['perm_two']:.2f}]"
        lines.append(f"{mp.NICE[r['cell']]} & {mp.TG[r['target']]} & {f(r['mean_add'])} & {f(r['mean_clamp'])} & {f(r['std_add'], 3)} & {f(r['std_clamp'], 3)} & {f(r['ratio'])} ({f(r['ratio_lo'])}, {f(r['ratio_hi'])}){'$^{\\dagger}$' if r['clamp_name'][6] in 'de' else ''} & {f(r['chg_ratio']) if 'chg_ratio' in r else chr(8211)} & {ps} \\\\")
    F["table_main"] = "\n".join(lines)
    kt = json.loads((ROOT / "results" / "killtest.json").read_text())["layers"]["12"]
    F["table_kill"] = "\n".join(f"{f(t['target'])} & {f(t['std_add'], 3)} & {f(t['std_clamp'], 3)} & {f(t['ratio'])} & {f(t['r_p_e'], 3)} \\\\" for t in kt["targets"])
    # forest
    fr = prim
    n = len(fr)
    ys = list(range(n, 0, -1))
    F["forest_obs"] = " ".join(f"({r['ratio']:.3f},{y}) += ({r['ratio_hi'] - r['ratio']:.3f},0) -= ({r['ratio'] - r['ratio_lo']:.3f},0)" for r, y in zip(fr, ys))
    F["forest_pred"] = " ".join(f"({r['pred_ratio']:.3f},{y})" for r, y in zip(fr, ys))
    F["forest_ytick"] = ",".join(map(str, ys))
    short = {"qwen15_sentiment": "Qwen 1.5B sent.", "qwen_sentiment": "Qwen sent.", "qwen_formality": "Qwen form.", "qwen_sports": "Qwen sports", "gpt2m_sentiment": "GPT-2m sent.", "gpt2m_formality": "GPT-2m form.", "gpt2m_sports": "GPT-2m sports", "gpt2s_sentiment_sae": "GPT-2s SAE"}
    F["forest_ylabels"] = ",".join("{" + f"{short[r['cell']]} {mp.TG[r['target']]}" + "}" for r in fr)
    N["forest_ymax"] = str(n + 0.6)
    N["forest_h"] = f"{max(5, 0.26 * n + 0.9):.1f}"
    # controls table (mid target)
    cl = []
    for cname in order:
        if cname not in cells or cname == "gpt2s_sentiment" or "sae" in cname:
            continue
        c = cells[cname]
        def ms(nm):
            r = run(c, nm)
            if r is None:
                return "n/a"
            q = np.array(r["q"])
            return f"{q.mean():.2f} ({q.std(ddof=1):.2f})"
        fn = c["final_clamp"]["1"][0]
        cl.append(f"{mp.NICE[cname]} & {ms('base')} & {ms('add_t1')} & {ms(fn)} & {ms('own_t1')} & {ms('shuf_t1')} & {ms('rand_add')} & {ms('rand_clamp')} \\\\")
    F["table_ctrl"] = "\n".join(cl)
    # claims asserted against data
    ok_rand, own_le, shuf_ge = [], [], []
    for cname, c in cells.items():
        if "sae" in cname or cname == "gpt2s_sentiment":
            continue
        q = lambda nm: np.array(run(c, nm)["q"])
        base = q("base").mean()
        ok_rand.append(abs(q("rand_add").mean() - base) < 0.06 and abs(q("rand_clamp").mean() - base) < 0.06)
        own_le.append(q("own_t1").std(ddof=1) <= q(c["final_clamp"]["1"][0]).std(ddof=1))
        shuf_ge.append(q("shuf_t1").std(ddof=1) >= q("add_t1").std(ddof=1))
    N["_rand_ok"] = str(all(ok_rand))
    N["own_le"], N["shuf_ge"] = f"{sum(own_le)} of {len(own_le)}", f"{sum(shuf_ge)} of {len(shuf_ge)}"
    qs_ = [r_ for r_ in rows if r_["cell"] == "qwen_sentiment" and r_["target"] == 1][0]
    N["r_pe_add"] = f(qs_["r_pe_add"])
    # side effects table
    sl, klr = [], []
    for cname in order:
        if cname not in cells or cname == "gpt2s_sentiment":
            continue
        c = cells[cname]
        a = run(c, "add_t1")
        cl_ = run(c, c["final_clamp"]["1"][0])
        sl.append(f"{mp.NICE[cname]} & {f(a['kl'], 3)} & {f(cl_['kl'], 3)} & {f(a['ppl_nll'])} & {f(cl_['ppl_nll'])} & {f(a['distinct2'])} & {f(cl_['distinct2'])} \\\\")
        klr.append(cl_["kl"] / a["kl"])
    F["table_side"] = "\n".join(sl)
    names_ = [c_ for c_ in order if c_ in cells and c_ != "gpt2s_sentiment"]
    kls = {c_: v for c_, v in zip(names_, klr)}
    sent_ = [v for c_, v in kls.items() if "sentiment" in c_]
    oth_ = [v for c_, v in kls.items() if "sentiment" not in c_]
    N["kl_sent_lo"], N["kl_sent_hi"] = f(min(sent_)), f(max(sent_))
    N["kl_oth_lo"], N["kl_oth_hi"] = f(min(oth_)), f(max(oth_))
    sae_ = cells["gpt2s_sentiment_sae"]
    qs_b = np.array(run(sae_, "base")["q"]).mean()
    qs_a = [np.array(run(sae_, f"add_t{i}")["q"]).mean() for i in range(3)]
    N["sae_base"], N["sae_add_lo"], N["sae_add_hi"] = f(qs_b), f(min(qs_a)), f(max(qs_a))
    N["sae_kl_hi"] = f(max(run(sae_, f"add_t{i}")["kl"] for i in range(3)), 3)
    N["kl_ratio"] = f"{np.mean(klr):.1f}"
    N["kl_gt"] = f"{sum(x > 1 for x in klr)} of {len(klr)}"
    N["_kl_all_gt1"] = str(all(x > 1 for x in klr))
    # gain, layers, sampling
    g = json.loads((ROOT / "results" / "extra_gain.json").read_text())
    G = g["gain"]
    sm = lambda x: "under 0.001" if x < 0.001 else f"{x:.3f}"
    N["r2_last"], N["r2_mean"], N["r2_ld"], N["r2_both"] = sm(G["R2_last_proj"]), sm(G["R2_mean_proj"]), f"{G['R2_base_LD']:.2f}", f"{G['R2_base_LD_and_last_proj']:.2f}"
    N["sp_ld"] = f"{G['spearman_base_LD']:.2f}"
    N["cv_add"] = ", ".join(f"{x:.2f}" for x in G["cv_add_by_target"])
    N["sub_ratio"] = ", ".join(f"{m['ratio_sub_over_add']:.1f}" for m in g["subclamp"]["match"])
    lay = []
    lay_rows = {12: [t["ratio"] for t in kt["targets"]] + [kt["targets"][1]["r_p_e"]]}
    for L, v in g["layer_scan"].items():
        lay_rows[int(L)] = [t.get("ratio") for t in v["targets"]] + [v["targets"][1].get("r_p_e")]
    for L in sorted(lay_rows):
        r_ = lay_rows[L]
        lay.append(f"{L} & {f(r_[0])} & {f(r_[1])} & {f(r_[2])} & {f(r_[3], 2)} \\\\")
    F["table_layers"] = "\n".join(lay)
    hi = [lay_rows[L][i] for L in lay_rows for i in (1, 2)]
    N["lay_lo"], N["lay_hi"] = f(min(hi)), f(max(hi))
    N["lay_rmax"] = f(max(abs(lay_rows[L][3]) for L in lay_rows))
    s = json.loads((ROOT / "results" / "sampling.json").read_text())
    N["samp_add_b"], N["samp_add_w"] = f"{s['add']['between_var']:.3f}", f"{s['add']['within_var']:.3f}"
    N["samp_clamp_b"], N["samp_clamp_w"] = f"{s['clamp']['between_var']:.3f}", f"{s['clamp']['within_var']:.3f}"
    mt = json.loads((ROOT / "results" / "meta.json").read_text())
    pa = mt["all_matched"]
    N["pool_ratio"], N["pool_lo"], N["pool_hi"] = f(pa["ratio"], 3), f(pa["ci95"][0], 3), f(pa["ci95"][1], 3)
    N["pool_k"] = str(pa["k_cells"])
    N["pool_red"] = f"{100 * (1 - pa['ci95'][0]):.0f}"
    N["pool_q"], N["pool_qlo"], N["pool_qhi"] = f(mt["qwen"]["ratio"]), f(mt["qwen"]["ci95"][0]), f(mt["qwen"]["ci95"][1])
    N["pool_g"], N["pool_glo"], N["pool_ghi"] = f(mt["gpt2"]["ratio"]), f(mt["gpt2"]["ci95"][0]), f(mt["gpt2"]["ci95"][1])
    N["pool_kq"], N["pool_kg"] = str(mt["qwen"]["k_cells"]), str(mt["gpt2"]["k_cells"])
    cj = mt["cross_judge"]
    F["table_cj"] = "\n".join(f"{mp.NICE[x['cell']]} & {mp.TG[x['target']]} & {f(x['ratio_primary'])} ({f(x['ci_primary'][0])}, {f(x['ci_primary'][1])}) & {f(x['ratio_cross'])} ({f(x['ci_cross'][0])}, {f(x['ci_cross'][1])}) & {f(x['corr_judges'])} \\\\" for x in cj)
    N["cj_corr_lo"], N["cj_corr_hi"] = f(min(x["corr_judges"] for x in cj)), f(max(x["corr_judges"] for x in cj))
    N["cj_maxshift"] = f(max(abs(x["ratio_cross"] - x["ratio_primary"]) for x in cj))
    # assemble
    body = (PAPER / "template.tex").read_text()
    secs = {"ABSTRACT": T.ABSTRACT, "S1": T.S1, "S2": T.S2, "S3": T.S3, "S4": T.S4, "S5": T.S5, "S6": T.S6, "S7": T.S7, "S8": T.S8, "S9": T.S9, "S10": T.S10, "BIB": T.BIB}
    for k, v in secs.items():
        body = body.replace(f"%%{k}%%", v.strip())
    body = body.replace("%%NUMBERS%%", "")
    toks = {**N, **F}
    for k, v in toks.items():
        body = body.replace(f"@@{k}@@", str(v))
    left = re.findall(r"@@[a-zA-Z0-9_]+@@", body)
    if left:
        raise SystemExit(f"unreplaced tokens: {sorted(set(left))}")
    (PAPER / "main.tex").write_text(body)
    (PAPER / "numbers.json").write_text(json.dumps({k: v for k, v in N.items()}, indent=1))
    print({k: v for k, v in N.items() if k.startswith("_") or k in ("n_cells", "n_prim", "ratio_lo", "ratio_hi", "p_holm_min", "kl_ratio")})


if __name__ == "__main__":
    main()
