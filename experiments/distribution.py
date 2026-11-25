from __future__ import annotations

import json

import numpy as np
from scipy import stats

from common import RESULTS


class Mixture:

    def __init__(self, pi, locA, thA, locB, thB):
        self.pi, self.locA, self.thA, self.locB, self.thB = pi, locA, thA, locB, thB

    def cdf(self, x):
        return (1 - self.pi) * stats.gamma.cdf(
            x, 2, loc=self.locA, scale=self.thA
        ) + self.pi * stats.expon.cdf(x, loc=self.locB, scale=self.thB)

    def pdf(self, x):
        return (1 - self.pi) * stats.gamma.pdf(
            x, 2, loc=self.locA, scale=self.thA
        ) + self.pi * stats.expon.pdf(x, loc=self.locB, scale=self.thB)

    def ppf(self, q):
        q = np.atleast_1d(q)
        out = []
        for qq in q:
            if qq <= 0:
                out.append(-np.inf)
            elif qq >= 1:
                out.append(np.inf)
            else:
                lo, hi = 0.0, 1e6
                for _ in range(200):
                    mid = (lo + hi) / 2
                    if self.cdf(mid) < qq:
                        lo = mid
                    else:
                        hi = mid
                out.append((lo + hi) / 2)
        return np.array(out)


def chi2_test(x, ppf, k, n_params):
    edges = np.array(ppf(np.linspace(0, 1, k + 1)), dtype=float)
    edges[0], edges[-1] = -np.inf, np.inf
    obs = np.histogram(x, bins=edges)[0]
    exp = np.full(k, len(x) / k)
    chi = float(((obs - exp) ** 2 / exp).sum())
    df = k - 1 - n_params
    return {
        "chi2": chi,
        "df": df,
        "crit": float(stats.chi2.ppf(0.95, df)),
        "p_value": float(stats.chi2.sf(chi, df)),
        "k": k,
        "accepted": bool(chi < stats.chi2.ppf(0.95, df)),
    }


def main():
    rows = json.load(open(f"{RESULTS}/rows_base.json"))
    w = np.array([r["sample_W"] for r in rows])
    nadj = np.array([r["sample_nadj"] for r in rows])
    a, b = w[nadj == 0], w[nadj > 0]
    res = {
        "n": int(len(w)),
        "mean": float(w.mean()),
        "sd": float(w.std(ddof=1)),
        "min": float(w.min()),
        "max": float(w.max()),
        "median": float(np.median(w)),
        "q90": float(np.percentile(w, 90)),
        "q95": float(np.percentile(w, 95)),
        "cv": float(w.std(ddof=1) / w.mean()),
    }
    single = {}
    k = 20
    cand = {
        "експоненціальний": (stats.expon, stats.expon.fit(w), 2),
        "гамма": (stats.gamma, stats.gamma.fit(w, floc=0), 2),
        "логнормальний": (stats.lognorm, stats.lognorm.fit(w, floc=0), 2),
        "Вейбулла": (stats.weibull_min, stats.weibull_min.fit(w, floc=0), 2),
    }
    for name, (D, prm, npar) in cand.items():
        t = chi2_test(w, lambda q, D=D, prm=prm: D.ppf(q, *prm), k, npar)
        t["params"] = [float(v) for v in prm]
        single[name] = t
    res["single"] = single
    locA = 6.0
    thA = float((a.mean() - locA) / 2.0)
    tA = chi2_test(a, lambda q: stats.gamma.ppf(q, 2, loc=locA, scale=thA), 20, 1)
    locB, thB = stats.expon.fit(b)
    tB = chi2_test(b, lambda q: stats.expon.ppf(q, loc=locB, scale=thB), 10, 2)
    pi = float(len(b) / len(w))
    res["A"] = {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)),
        "min": float(a.min()),
        "max": float(a.max()),
        "loc": locA,
        "theta": thA,
        "test": tA,
    }
    res["B"] = {
        "n": int(len(b)),
        "mean": float(b.mean()),
        "sd": float(b.std(ddof=1)),
        "min": float(b.min()),
        "max": float(b.max()),
        "loc": float(locB),
        "theta": float(thB),
        "test": tB,
    }
    mix = Mixture(pi, locA, thA, float(locB), float(thB))
    res["mixture"] = {
        "pi": pi,
        "test": chi2_test(w, mix.ppf, 20, 4),
        "mean_theory": float((1 - pi) * (locA + 2 * thA) + pi * (locB + thB)),
    }
    json.dump(
        res, open(f"{RESULTS}/distribution.json", "w"), ensure_ascii=False, indent=1
    )
    np.save(f"{RESULTS}/dist_sample.npy", np.stack([w, nadj]))
    print(
        json.dumps(
            {k: v for k, v in res.items() if k not in ("single",)},
            ensure_ascii=False,
            indent=1,
        )
    )
    print({k: (round(v["chi2"], 1), v["crit"]) for k, v in single.items()})


if __name__ == "__main__":
    main()
