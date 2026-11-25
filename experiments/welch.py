from __future__ import annotations

import json

import numpy as np
from scipy import stats

from common import RESULTS, column

P_RUNS = 100


def welch_anova(groups):
    k = len(groups)
    n = np.array([len(g) for g in groups], dtype=float)
    m = np.array([np.mean(g) for g in groups])
    v = np.array([np.var(g, ddof=1) for g in groups])
    w = n / v
    sw = w.sum()
    mw = (w * m).sum() / sw
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    lam = ((1 - w / sw) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * lam
    F = a / b
    df1, df2 = k - 1, (k ** 2 - 1) / (3 * lam)
    return {"F": float(F), "df1": df1, "df2": float(df2),
            "F_crit": float(stats.f.ppf(0.95, df1, df2)), "p_value": float(stats.f.sf(F, df1, df2)),
            "sd": [float(np.sqrt(x)) for x in v], "means": m.tolist()}


def main():
    names = ["base", "mod2", "mod3"]
    rows = {nm: json.load(open(f"{RESULTS}/rows_{nm}.json")) for nm in names}
    g = {nm: column(rows[nm], "W_mean")[:P_RUNS] for nm in names}
    out = {"anova": welch_anova([g[nm] for nm in names]), "pairs": {}}
    for a, b in (("base", "mod2"), ("base", "mod3"), ("mod2", "mod3")):
        t = stats.ttest_ind(g[a], g[b], equal_var=False)
        va, vb = np.var(g[a], ddof=1) / len(g[a]), np.var(g[b], ddof=1) / len(g[b])
        df = (va + vb) ** 2 / (va ** 2 / (len(g[a]) - 1) + vb ** 2 / (len(g[b]) - 1))
        out["pairs"][f"{a}-{b}"] = {"t": float(t.statistic), "df": float(df),
                                     "t_crit": float(stats.t.ppf(0.975, df)),
                                     "p_value": float(t.pvalue)}
    json.dump(out, open(f"{RESULTS}/welch.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
