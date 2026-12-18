import json
from pathlib import Path
import numpy as np
from analysis.cells import load_cells, table, controls, run

ROOT = Path(__file__).resolve().parents[1]
NICE = {"qwen_sentiment": "Qwen sentiment", "qwen_formality": "Qwen formality", "qwen_sports": "Qwen sports", "qwen15_sentiment": "Qwen 1.5B sentiment", "gpt2m_sentiment": "GPT-2 medium sentiment",
        "gpt2m_formality": "GPT-2 medium formality", "gpt2m_sports": "GPT-2 medium sports", "gpt2s_sentiment": "GPT-2 small sentiment", "gpt2s_sentiment_sae": "GPT-2 small, SAE feature"}
TG = ["25\\%", "50\\%", "75\\%"]


def coords(xs, ys):
    return " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(xs, ys))


def ecdf(q, lo=0.0, hi=1.0):
    q = np.sort(np.asarray(q))
    n = len(q)
    xs = np.concatenate([[lo], q, [hi]])
    ys = np.concatenate([[0.0], np.arange(1, n + 1) / n, [1.0]])
    return coords(xs, ys)


def final_name(c, i):
    return c["final_clamp"][str(i)][0]


def fig_hist(c):
    p = np.array(c["pre_proj"]) / c["sigma"]
    a = c["lv_add"][1]
    k = c["final_clamp"]["1"][1]
    lo, hi, w = -3.0, k + 5.0, 0.5
    edges = np.arange(lo, hi + w, w)
    h0, _ = np.histogram(p, edges)
    h1, _ = np.histogram(p + a, edges)
    sp = np.zeros(len(edges) - 1)
    j = int((k - lo) // w)
    sp[min(j, len(sp) - 1)] = len(p)
    f = lambda h: coords(edges[:-1], h) + f" ({edges[-1]:.4f},0)"
    return f(h0), f(h1), f(sp), k, a


def fig_frontier():
    kt = json.loads((ROOT / "results" / "killtest.json").read_text())["layers"]["12"]["sweep"]
    return (coords([r["mean"] for r in kt["add"]], [r["std"] for r in kt["add"]]), coords([r["mean"] for r in kt["clamp"]], [r["std"] for r in kt["clamp"]]))


def build(cells):
    rows = table(cells)
    F = {}
    N = {}
    c = cells["qwen_sentiment"]
    F["hist0"], F["hist1"], F["hist2"], N["k_mid"], N["a_mid"] = fig_hist(c)
    N["k_mid"], N["a_mid"] = f"{N['k_mid']:.1f}", f"{N['a_mid']:.1f}"
    F["ecdf_add"] = ecdf(run(c, "add_t1")["qlogit"], -4.7, 4.7)
    F["ecdf_clamp"] = ecdf(run(c, final_name(c, 1))["qlogit"], -4.7, 4.7)
    F["ecdf_own"] = ecdf(run(c, "own_t1")["qlogit"], -4.7, 4.7)
    F["ecdf_shuf"] = ecdf(run(c, "shuf_t1")["qlogit"], -4.7, 4.7)
    F["ecdf_base"] = ecdf(run(c, "base")["qlogit"], -4.7, 4.7)
    F["front_add"], F["front_clamp"] = fig_frontier()
    pp = np.array(c["pre_proj"]) / c["sigma"]
    F["sc_add"] = coords(pp, run(c, "add_t1")["qlogit"])
    F["sc_clamp"] = coords(pp, run(c, final_name(c, 1))["qlogit"])
    return rows, F, N
