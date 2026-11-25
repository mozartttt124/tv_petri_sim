from __future__ import annotations

import json
import statistics
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import RESULTS, TVParams, run_model

SEEDS = [11, 12, 13, 14, 15]
T_LONG = 400_000.0
STEP = 2_000.0


def running_means(seed: int, prm: TVParams = TVParams()):
    pts = []

    def obs(t, sim):
        rec = sim.net.recorder
        ts = {x.short: x for x in sim.net.transitions}
        w = statistics.fmean(rec.sojourn) if rec.sojourn else float("nan")
        pts.append(
            (
                t,
                w,
                ts["T2"].integral / (prm.n_controllers * t),
                ts["T5"].integral / (prm.n_adjusters * t),
            )
        )

    run_model(
        prm, t_mod=T_LONG, t_warm=0.0, seed=seed, observe_every=STEP, observer=obs
    )
    return np.array(pts)


def first_T(curves: np.ndarray, col: int, eps: float) -> float:
    t = curves[0][:, 0]
    vals = np.stack([c[:, col] for c in curves])
    spread = vals.max(axis=0) - vals.min(axis=0)
    ok = spread < eps
    for k in range(len(t)):
        if ok[k:].all():
            return float(t[k])
    return float("nan")


def instant_queues(args):
    seed, prm = args
    pts = []

    def obs(t, sim):
        ps = {p.short: p for p in sim.net.places}
        pts.append((ps["P2"].mark, ps["P6"].mark))

    run_model(
        prm,
        t_mod=60_000.0,
        t_warm=0.0,
        seed=seed,
        observe_every=500.0,
        observer=obs,
    )
    return np.array(pts)


def main():
    with ProcessPoolExecutor(2) as ex:
        curves = list(ex.map(running_means, SEEDS))
    np.save(f"{RESULTS}/transient_curves.npy", np.stack(curves))
    crit = {
        "U_ctrl": {"eps": 0.01, "T": first_T(curves, 2, 0.01)},
        "U_adj": {"eps": 0.04, "T": first_T(curves, 3, 0.04)},
        "W_10": {"eps": 10.0, "T": first_T(curves, 1, 10.0)},
    }
    spread = {}
    for tt in (20_000, 50_000, 100_000, 200_000, 400_000):
        k = int(tt / STEP) - 1
        row = np.array([c[k] for c in curves])
        spread[str(tt)] = {
            "W": [float(x) for x in row[:, 1]],
            "U_ctrl": [float(x) for x in row[:, 2]],
            "U_adj": [float(x) for x in row[:, 3]],
        }
    n = 300
    empty = TVParams()
    steady = TVParams(init_q_insp=1, init_q_adj=12)
    with ProcessPoolExecutor(2) as ex:
        a0 = np.stack(
            list(ex.map(instant_queues, [(5000 + i, empty) for i in range(n)]))
        )
        a1 = np.stack(
            list(ex.map(instant_queues, [(5000 + i, steady) for i in range(n)]))
        )
    np.save(f"{RESULTS}/welch_empty.npy", a0.mean(axis=0))
    np.save(f"{RESULTS}/welch_steady.npy", a1.mean(axis=0))
    out = {
        "criterion": crit,
        "spread": spread,
        "seeds": SEEDS,
        "T_long": T_LONG,
        "step": STEP,
    }
    json.dump(
        out, open(f"{RESULTS}/transient.json", "w"), ensure_ascii=False, indent=2
    )
    print(json.dumps(crit, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
