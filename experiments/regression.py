from __future__ import annotations

import json

import numpy as np

from common import RESULTS, TVParams, replicate, column, mean_ci, theory
from modifications import steady_init

LEVELS = [
    5.75,
    6.0,
    6.25,
    6.5,
    7.0,
    7.5,
    8.0,
]
P_RUNS = 100


def ols(f_cols, y):
    X = np.column_stack([np.ones(len(y))] + f_cols)
    b = np.linalg.solve(X.T @ X, X.T @ y)
    yhat = X @ b
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return b.tolist(), float(np.sqrt(max(0.0, 1 - ss_res / ss_tot))), yhat.tolist()


def main():
    x_cr = None
    data = []
    for i, x in enumerate(LEVELS):
        prm = TVParams(arr_a=x - 2.0, arr_b=x + 2.0)
        th = theory(prm)
        prm0 = steady_init(prm)
        rows = replicate(prm0, P_RUNS, seed0=500_000 + 1000 * i)
        item = {"x": x, "theory": th}
        for key in ("W_mean", "U_ctrl", "U_adj", "Lq_adj"):
            m, s, h = mean_ci(column(rows, key))
            item[key] = {"mean": m, "sd": s, "ci95": h}
        data.append(item)
        print(x, round(item["W_mean"]["mean"], 2), round(item["U_ctrl"]["mean"], 4))
    base = TVParams()
    n_insp = 1 / (1 - base.p_fail)
    x_cr = n_insp * (base.insp_a + base.insp_b) / 2 / base.n_controllers
    x = np.array(LEVELS)
    u = np.array([d["U_ctrl"]["mean"] for d in data])
    w = np.array([d["W_mean"]["mean"] for d in data])
    bU, rU, uhat = ols([1 / x], u)
    bW, rW, what = ols([1 / (x - x_cr)], w)
    bL, rL, lhat = ols([x, x**2], w)
    out = {
        "levels": data,
        "x_cr": x_cr,
        "U_model": {"b": bU, "R": rU, "fit": uhat, "form": "U = b0 + b1 / x"},
        "W_model": {
            "b": bW,
            "R": rW,
            "fit": what,
            "form": "W = b0 + b1 / (x - x_cr)",
        },
        "W_quad": {"b": bL, "R": rL, "fit": lhat, "form": "W = b0 + b1 x + b2 x^2"},
    }
    json.dump(
        out, open(f"{RESULTS}/regression.json", "w"), ensure_ascii=False, indent=1
    )
    print("x_cr", x_cr, "U:", bU, rU, "W:", bW, rW, "quad:", bL, rL)


if __name__ == "__main__":
    main()
