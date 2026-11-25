from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

from common import (
    RESULTS,
    T_MOD,
    T_WARM,
    TVParams,
    replicate,
    column,
    mean_ci,
    run_model,
    theory,
)

P_RUNS = 100


def queue_dynamics(
    seed: int, prm: TVParams, t_mod: float = 30_000.0, every: float = 250.0
):
    pts = []

    def obs(t, sim):
        ps = {p.short: p for p in sim.net.places}
        pts.append((t, ps["P2"].mark, ps["P6"].mark, ps["P5"].mark))

    run_model(
        prm, t_mod=t_mod, t_warm=0.0, seed=seed, observe_every=every, observer=obs
    )
    return np.array(pts)


def steady_init(prm: TVParams, seed: int = 99) -> TVParams:
    r, _ = run_model(prm, t_mod=300_000.0, t_warm=30_000.0, seed=seed)
    return TVParams(
        **{
            **prm.__dict__,
            "init_q_insp": int(round(r["Lq_insp"])),
            "init_q_adj": int(round(r["Lq_adj"])),
        }
    )


def summarize_rows(
    rows,
    keys=(
        "W_mean",
        "U_ctrl",
        "U_adj",
        "Lq_insp",
        "Lq_adj",
        "throughput",
        "W_std",
        "U_extra",
    ),
):
    out = {}
    for k in keys:
        x = column(rows, k)
        x = x[~np.isnan(x)]
        if len(x) > 1:
            m, s, h = mean_ci(x)
            out[k] = {
                "mean": m,
                "sd": s,
                "ci95": h,
                "eps_cheb": s * math.sqrt(20 / len(x)),
            }
    return out


def mod1_dynamics():
    prm = TVParams(batch=2)
    with ProcessPoolExecutor(2) as ex:
        dyn = list(ex.map(queue_dynamics, [21, 22, 23], [prm] * 3))
    np.save(f"{RESULTS}/mod1_dynamics.npy", np.stack(dyn))
    r, _ = run_model(prm, t_mod=T_MOD, t_warm=T_WARM, seed=5)
    slopes = []
    for d in dyn:
        half = len(d) // 2
        slopes.append(float(np.polyfit(d[half:, 0], d[half:, 1], 1)[0]))
    return {
        "single_run": {
            k: r[k]
            for k in (
                "W_mean",
                "U_ctrl",
                "U_adj",
                "throughput",
                "Lq_insp",
                "in_system_end",
                "arrived",
            )
        },
        "theory": theory(prm),
        "queue_growth_per_min": slopes,
    }


def mod1_search():
    res = []
    for m in (2, 3, 4, 5, 6):
        for k in (1, 2, 3):
            prm = TVParams(batch=2, n_controllers=m, n_adjusters=k)
            th = theory(prm)
            item = {
                "m": m,
                "k": k,
                "rho_ctrl": th["rho_ctrl"],
                "rho_adj": th["rho_adj"],
                "workers": m + k,
            }
            if th["rho_ctrl"] < 1 and th["rho_adj"] < 1:
                prm0 = steady_init(prm)
                item["init"] = [prm0.init_q_insp, prm0.init_q_adj]
                rows = replicate(prm0, P_RUNS, seed0=300_000 + 100 * m + 10 * k)
                item["stats"] = summarize_rows(rows)
                item["stable"] = True
            else:
                item["stable"] = False
            res.append(item)
            print("mod1", m, k, item.get("stats", {}).get("W_mean", {}).get("mean"))
    return res


def anova_one_factor(groups):
    q = len(groups)
    p = min(len(g) for g in groups)
    y = np.array([g[:p] for g in groups])
    yj = y.mean(axis=1)
    yall = y.mean()
    ss_f = p * float(((yj - yall) ** 2).sum())
    ss_r = float(((y - yj[:, None]) ** 2).sum())
    df_f, df_r = q - 1, q * (p - 1)
    d_f, d_r = ss_f / df_f, ss_r / df_r
    F = d_f / d_r
    F_crit = float(stats.f.ppf(0.95, df_f, df_r))
    return {
        "q": q,
        "p": p,
        "means": yj.tolist(),
        "grand_mean": float(yall),
        "SS_F": ss_f,
        "SS_R": ss_r,
        "df_F": df_f,
        "df_R": df_r,
        "D_F": d_f,
        "D_R": d_r,
        "F": F,
        "F_crit": F_crit,
        "p_value": float(stats.f.sf(F, df_f, df_r)),
    }


def anova_pairwise():
    names = ["base", "mod2", "mod3"]
    rows = {n: json.load(open(f"{RESULTS}/rows_{n}.json")) for n in names}
    out = {}
    for key in ("W_mean", "U_ctrl", "U_adj"):
        groups = [column(rows[n], key)[:P_RUNS] for n in names]
        out[key] = anova_one_factor(groups)
    pairs = {}
    for a, b in (("base", "mod2"), ("base", "mod3"), ("mod2", "mod3")):
        g = [column(rows[a], "W_mean")[:P_RUNS], column(rows[b], "W_mean")[:P_RUNS]]
        pairs[f"{a}-{b}"] = anova_one_factor(g)
    out["pairs_W"] = pairs
    return out


def proposals():
    cases = {
        "+1 настроювач": TVParams(n_adjusters=2),
        "+1 контролер": TVParams(n_controllers=3),
        "+1 настроювач, мод. 2": TVParams(n_adjusters=2, p_direct=0.4),
        "+1 настроювач, +1 контролер": TVParams(n_adjusters=2, n_controllers=3),
    }
    out = {}
    for i, (name, prm) in enumerate(cases.items()):
        prm0 = steady_init(prm)
        rows = replicate(prm0, P_RUNS, seed0=400_000 + 1000 * i)
        out[name] = {
            "params": prm0.__dict__,
            "theory": theory(prm),
            "stats": summarize_rows(rows),
        }
        print(name, out[name]["stats"]["W_mean"]["mean"])
    return out


if __name__ == "__main__":
    result = {"mod1_dynamics": mod1_dynamics()}
    print(result["mod1_dynamics"])
    result["anova"] = anova_pairwise()
    print(
        {
            k: (v.get("F"), v.get("F_crit"))
            for k, v in result["anova"].items()
            if k != "pairs_W"
        }
    )
    result["proposals"] = proposals()
    result["mod1_search"] = mod1_search()
    json.dump(
        result,
        open(f"{RESULTS}/modifications.json", "w"),
        ensure_ascii=False,
        indent=1,
    )
