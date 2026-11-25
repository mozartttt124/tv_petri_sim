from __future__ import annotations

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Dict, List, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.tv_model import TVParams, run_model, theory, VARIANTS

RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

T_MOD = 100_000.0
T_WARM = 10_000.0


def _one(args):
    prm, t_mod, t_warm, seed = args
    r, _ = run_model(prm, t_mod=t_mod, t_warm=t_warm, seed=seed)
    return r


def replicate(
    prm: TVParams,
    n: int,
    t_mod: float = T_MOD,
    t_warm: float = T_WARM,
    seed0: int = 1000,
    workers: int = 2,
) -> List[Dict[str, float]]:
    tasks = [(prm, t_mod, t_warm, seed0 + i) for i in range(n)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_one, tasks))
    return [_one(t) for t in tasks]


def column(rows: Sequence[Dict[str, float]], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=float)


def mean_ci(x: np.ndarray, beta: float = 0.95):
    from scipy import stats

    x = np.asarray(x, dtype=float)
    m = float(np.mean(x))
    s = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    h = (
        float(stats.t.ppf((1 + beta) / 2, len(x) - 1) * s / math.sqrt(len(x)))
        if len(x) > 1
        else math.nan
    )
    return m, s, h
