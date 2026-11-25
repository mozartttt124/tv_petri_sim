from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from common import RESULTS, TVParams, replicate, column, mean_ci

T_LONG, W_LONG = 2_000_000.0, 250_000.0
EPS_W = 5.0
P_PILOT = 20


def series(name, prm, p_min=20, seed0=0):
    out_file = f"{RESULTS}/long_{name}.json"
    if os.path.exists(out_file):
        print("skip", name)
        return
    pilot = replicate(prm, P_PILOT, t_mod=T_LONG, t_warm=W_LONG, seed0=seed0)
    s = float(np.std(column(pilot, "W_mean"), ddof=1))
    p_need = max(20, math.ceil(20 * (s / EPS_W) ** 2))
    p = max(p_need, p_min)
    rows = pilot
    if p > P_PILOT:
        rows = pilot + replicate(prm, p - P_PILOT, t_mod=T_LONG, t_warm=W_LONG,
                                 seed0=seed0 + P_PILOT)
    while True:
        sd = float(np.std(column(rows, "W_mean"), ddof=1))
        if sd * math.sqrt(20 / len(rows)) <= EPS_W:
            break
        p_more = math.ceil(20 * (sd / EPS_W) ** 2) - len(rows)
        rows = rows + replicate(prm, max(p_more, 1), t_mod=T_LONG, t_warm=W_LONG,
                                seed0=seed0 + len(rows))
    summary = {}
    for key in rows[0]:
        x = column(rows, key)
        x = x[~np.isnan(x)]
        if len(x) > 1:
            m, sd, h = mean_ci(x)
            summary[key] = {"mean": m, "sd": sd, "ci95": h, "min": float(x.min()),
                            "max": float(x.max())}
    res = {"name": name, "params": prm.__dict__, "T_mod": T_LONG, "T_warm": W_LONG,
           "sigma_pilot": s, "p_needed": p_need, "p": len(rows),
           "eps_cheb": summary["W_mean"]["sd"] * math.sqrt(20 / len(rows)),
           "summary": summary}
    json.dump(res, open(out_file, "w"), ensure_ascii=False, indent=1)
    json.dump(rows, open(f"{RESULTS}/long_rows_{name}.json", "w"))
    print(name, "p =", len(rows), "W =", round(summary["W_mean"]["mean"], 2), "+-",
          round(summary["W_mean"]["ci95"], 2), flush=True)


def sensitivity():
    out_file = f"{RESULTS}/long_sensitivity.json"
    if os.path.exists(out_file):
        return
    prm = TVParams(init_q_insp=1, init_q_adj=12)
    res = []
    for t_mod, t_warm, n, seed0 in ((500_000.0, 100_000.0, 96, 710_000),
                                    (1_000_000.0, 200_000.0, 96, 720_000)):
        rows = replicate(prm, n, t_mod=t_mod, t_warm=t_warm, seed0=seed0)
        m, sd, h = mean_ci(column(rows, "W_mean"))
        res.append({"T_mod": t_mod, "T_warm": t_warm, "p": n, "W_mean": m, "sd": sd, "ci95": h,
                    "U_adj": float(column(rows, "U_adj").mean()),
                    "Lq_adj": float(column(rows, "Lq_adj").mean())})
        print("sens", t_mod, round(m, 2), "+-", round(h, 2), flush=True)
    json.dump(res, open(out_file, "w"), ensure_ascii=False, indent=1)


def init_from(mods, name):
    p = mods["proposals"][name]["params"]
    return TVParams(**p)


if __name__ == "__main__":
    mods = json.load(open(f"{RESULTS}/modifications.json"))
    plan = [
        ("base", TVParams(init_q_insp=1, init_q_adj=12), 128),
        ("mod2", TVParams(p_direct=0.4, init_q_adj=4), 20),
        ("mod3", TVParams(extra_stage=True), 20),
        ("mod23", TVParams(p_direct=0.4, extra_stage=True), 20),
        ("p_ctrl", init_from(mods, "+1 контролер"), 20),
        ("p_adj", init_from(mods, "+1 настроювач"), 20),
        ("p_adj_mod2", init_from(mods, "+1 настроювач, мод. 2"), 20),
        ("p_adj_ctrl", init_from(mods, "+1 настроювач, +1 контролер"), 20),
    ]
    for i, (name, prm, pmin) in enumerate(plan):
        series(name, prm, p_min=pmin, seed0=800_000 + 10_000 * i)
    sensitivity()
    print("DONE", flush=True)
