import numpy as np
from scipy import stats


def pitman_morgan(x, y):
    """one-sided p for H1: var(x) < var(y), paired samples."""
    n = len(x)
    r = np.corrcoef(x + y, x - y)[0, 1]
    t = r * np.sqrt((n - 2) / (1 - r ** 2))
    return float(t), float(stats.t.cdf(t, n - 2))


def boot_ratio(x, y, B=10000, seed=0, stat=np.std):
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, (B, n))
    r = stat(x[idx], axis=1, ddof=1) / stat(y[idx], axis=1, ddof=1)
    return float(np.std(x, ddof=1) / np.std(y, ddof=1)), [float(v) for v in np.percentile(r, [2.5, 97.5])]


def boot_diff(x, y, f, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, (B, n))
    d = np.array([f(x[i]) - f(y[i]) for i in idx])
    return float(f(x) - f(y)), [float(v) for v in np.percentile(d, [2.5, 97.5])]


def tost_paired(x, y, margin):
    d = x - y
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    t1 = (d.mean() + margin) / se
    t2 = (d.mean() - margin) / se
    p = max(1 - stats.t.cdf(t1, n - 1), stats.t.cdf(t2, n - 1))
    return float(d.mean()), float(se), float(p)


def mcnemar_exact(a_fail, b_fail):
    b = int(np.sum(a_fail & ~b_fail))
    c = int(np.sum(~a_fail & b_fail))
    n = b + c
    p = 1.0 if n == 0 else float(stats.binomtest(min(b, c), n, 0.5).pvalue)
    return b, c, p


def holm(ps, alpha=0.05):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def anova_split(scores):
    """scores [n_prompts, k_seeds] -> (between-prompt var, within-prompt var), one-way random effects."""
    n, k = scores.shape
    ms_w = scores.var(axis=1, ddof=1).mean()
    ms_b = k * scores.mean(1).var(ddof=1)
    return float(max((ms_b - ms_w) / k, 0.0)), float(ms_w)


def paired_perm_ratio(x, y, B=20000, seed=0):
    """paired label-swap permutation test for equal dispersion; statistic log(std(x)/std(y)) after centering each arm.
    returns (observed log ratio, p one-sided for x less dispersed, p two-sided). Valid for bounded, skewed paired scores."""
    rng = np.random.default_rng(seed)
    xc, yc = x - x.mean(), y - y.mean()
    obs = np.log(xc.std(ddof=1) / yc.std(ddof=1))
    sw = rng.random((B, len(x))) < 0.5
    a = np.where(sw, yc, xc)
    b = np.where(sw, xc, yc)
    st = np.log(a.std(axis=1, ddof=1) / b.std(axis=1, ddof=1))
    p_one = float((np.sum(st <= obs) + 1) / (B + 1))
    p_two = float((np.sum(np.abs(st) >= abs(obs)) + 1) / (B + 1))
    return float(obs), p_one, p_two
