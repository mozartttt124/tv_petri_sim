from __future__ import annotations

import json
import math
import sys

import numpy as np

from common import RESULTS, T_MOD, T_WARM, TVParams, replicate, column, mean_ci

VARIANTS = {
    "base": TVParams(init_q_insp=1, init_q_adj=12),
    "mod2": TVParams(p_direct=0.4, init_q_adj=4),
    "mod3": TVParams(extra_stage=True),
    "mod23": TVParams(p_direct=0.4, extra_stage=True),
}
SEEDS = {"base": 100_000, "mod2": 100_000, "mod3": 200_000, "mod23": 300_000}
EPS = {"W_mean": 5.0, "U_ctrl": 0.005, "U_adj": 0.01}
P_PILOT = 100


def needed_runs(sigma: float, eps: float, beta: float = 0.95) -> int:
    return max(20, math.ceil(sigma**2 / (eps**2 * (1 - beta))))


def run_series(name: str, prm: TVParams, seed0: int):
    pilot = replicate(prm, P_PILOT, seed0=seed0)
    plan = {}
    for key, eps in EPS.items():
        s = float(np.std(column(pilot, key), ddof=1))
        plan[key] = {"sigma_pilot": s, "eps": eps, "p": needed_runs(s, eps)}
    p = max(v["p"] for v in plan.values())
    rows = pilot + (
        replicate(prm, p - P_PILOT, seed0=seed0 + P_PILOT) if p > P_PILOT else []
    )
    rows = rows[: max(p, P_PILOT)]
    summary = {}
    for key in rows[0]:
        x = column(rows, key)
        x = x[~np.isnan(x)]
        if len(x) > 1:
            m, s, h = mean_ci(x)
            summary[key] = {
                "mean": m,
                "sd": s,
                "ci95": h,
                "min": float(x.min()),
                "max": float(x.max()),
            }
    realized = {k: summary[k]["sd"] * math.sqrt(20.0 / len(rows)) for k in EPS}
    out = {
        "name": name,
        "params": prm.__dict__,
        "T_mod": T_MOD,
        "T_warm": T_WARM,
        "plan": plan,
        "p": len(rows),
        "realized_eps": realized,
        "summary": summary,
    }
    json.dump(
        out,
        open(f"{RESULTS}/series_{name}.json", "w"),
        ensure_ascii=False,
        indent=1,
    )
    json.dump(rows, open(f"{RESULTS}/rows_{name}.json", "w"))
    print(
        name,
        "p =",
        len(rows),
        {
            k: round(v["mean"], 4)
            for k, v in summary.items()
            if k in ("W_mean", "U_ctrl", "U_adj", "Lq_adj", "W_std")
        },
        realized,
    )


if __name__ == "__main__":
    names = sys.argv[1:] or list(VARIANTS)
    for i, n in enumerate(names):
        run_series(n, VARIANTS[n], seed0=SEEDS[n])
